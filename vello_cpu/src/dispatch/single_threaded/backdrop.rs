// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Resolve background reads in paint order. Each open source advances a
//! cursor through its own nodes. A read flushes only the interval since
//! the last read, into a surface covering that source's sampling region.
//! Final scene rendering uses the resolved images like ordinary filters.

use super::{FilterContext, FineKernel, FineRenderParams, SingleThreadedDispatcher};
use alloc::{vec, vec::Vec};
#[cfg(not(feature = "std"))]
use vello_common::kurbo::common::FloatFuncs as _;
use vello_common::{
    encode::EncodedPaint,
    fearless_simd::Simd,
    filter::FilterData,
    filter_effects::{Filter, FilterPrimitive},
    geometry::{PaddingU16, RectU16},
    kurbo::{Affine, Rect},
    paint::ImageResolver,
    pixmap::Pixmap,
    record::{LayerProps, Node, RecordedLayerKind},
    util::RectExt,
};

#[derive(Debug)]
pub(super) struct Read {
    id: usize,
    ancestors: usize,
    bounds: RectU16,
}

#[derive(Clone, Copy)]
struct PrefixPlan {
    region: RectU16,
    last_read: usize,
}

struct Prefix {
    // Layer index, or the sentinel layers.len() for the scene.
    id: usize,
    region: RectU16,
    image: Option<Pixmap>,
    pending: Vec<Node>,
}

impl Prefix {
    fn new(id: usize, region: RectU16) -> Self {
        Self {
            id,
            region,
            image: None,
            pending: Vec::new(),
        }
    }

    fn add(&mut self, draws: core::ops::Range<u32>, layer: Option<u32>) {
        if !self.region.is_empty() && (!draws.is_empty() || layer.is_some()) {
            self.pending.push(Node { draws, layer });
        }
    }

    // Open groups have not applied their layer effects yet. Only source
    // pixels contribute, in order from the sampled root to the current layer.
    fn composite(&self, output: &mut Pixmap, bounds: RectU16) {
        let Some(image) = &self.image else { return };
        let overlap = self.region.intersect(bounds);
        if overlap.is_empty() {
            return;
        }
        let count = usize::from(overlap.width());
        for y in overlap.y0..overlap.y1 {
            let src_at = usize::from(y - self.region.y0) * usize::from(self.region.width())
                + usize::from(overlap.x0 - self.region.x0);
            // An enclosing filter can shift an input partially off the
            // top or left of its parent. Keep the original output stride.
            let dst_at = usize::from(output.height() - (bounds.y1 - y))
                * usize::from(output.width())
                + usize::from(output.width() - (bounds.x1 - overlap.x0));
            let dst = &mut output.data_mut()[dst_at..][..count];
            let src = &image.data()[src_at..][..count];
            for (dst, src) in dst.iter_mut().zip(src) {
                if src.a == 0 {
                    continue;
                }
                if src.a == 255 || dst.a == 0 {
                    *dst = *src;
                    continue;
                }
                let inv = u16::from(255 - src.a);
                #[expect(clippy::cast_possible_truncation, reason = "Scaled by a unit factor.")]
                let over =
                    |s: u8, d: u8| s.saturating_add(((u16::from(d) * inv + 127) / 255) as u8);
                dst.r = over(src.r, dst.r);
                dst.g = over(src.g, dst.g);
                dst.b = over(src.b, dst.b);
                dst.a = over(src.a, dst.a);
            }
        }
    }
}

fn bytes(r: RectU16) -> usize {
    (usize::from(r.width()) * usize::from(r.height())).saturating_mul(4)
}

impl SingleThreadedDispatcher {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Device bounds saturate to the viewport."
    )]
    pub(super) fn record_backdrop(
        &mut self,
        bounds: Rect,
        transform: Affine,
        ancestors: usize,
        filter: Filter,
    ) {
        let bounds = RectU16::new(
            bounds.x0.floor() as u16,
            bounds.y0.floor() as u16,
            (bounds.x1.ceil() as u16).min(self.viewport.width()),
            (bounds.y1.ceil() as u16).min(self.viewport.height()),
        );
        if bounds.is_empty() {
            return;
        }
        let id = self.recorder.layers.len();
        // Keep placement tile-aligned for the bucketer. Sampling and mirror
        // extension must use the exact rectangle, before this padding.
        let data = FilterData {
            filter,
            transform,
            filter_padding: PaddingU16::ZERO,
            source_padding: PaddingU16::ZERO,
        };
        self.recorder.push_layer(
            LayerProps {
                blend_mode: crate::peniko::BlendMode::default(),
                opacity: 1.,
                mask: None,
                clip_path: None,
            },
            Some(data),
        );
        self.recorder.include_bounds(bounds);
        self.recorder.pop_layer();
        self.backdrops.push(Read {
            id,
            ancestors,
            bounds,
        });
    }

    fn parent_space(&self, id: usize, bounds: RectU16) -> RectU16 {
        if let RecordedLayerKind::Filter { filter_data, .. } = &self.recorder.layers[id].kind {
            bounds.relative_to_origin(filter_data.source_shift())
        } else {
            bounds
        }
    }

    // The recorder appends a layer before its descendants. Recover its open
    // ancestor chain using depth, without a second tree or recursive walks.
    fn prefix_regions(&self) -> Vec<PrefixPlan> {
        let root = self.recorder.layers.len();
        let mut regions = vec![
            PrefixPlan {
                region: RectU16::INVERTED,
                last_read: 0
            };
            root + 1
        ];
        let mut path = vec![root];
        let mut reads = self.backdrops.iter().peekable();
        for (id, layer) in self.recorder.layers.iter().enumerate() {
            path.truncate(layer.depth);
            if let Some(read) = reads.next_if(|r| r.id == id) {
                let mut bounds = read.bounds;
                let mut child = id;
                for &parent in path.iter().rev().take(read.ancestors.saturating_add(1)) {
                    if bounds.is_empty() {
                        break;
                    }
                    // A backdrop is usually the first child of its clip
                    // and effect layers. Those empty prefixes cost nothing.
                    let first = &self
                        .recorder
                        .layers
                        .get(parent)
                        .map_or(self.recorder.nodes.as_slice(), |layer| {
                            layer.nodes.as_slice()
                        })[0];
                    if !first.draws.is_empty() || first.layer.map(|i| i as usize) != Some(child) {
                        regions[parent]
                            .region
                            .union(bounds.snap_to_tile_coordinates());
                        regions[parent].last_read = id;
                    }
                    child = parent;
                    if parent != root {
                        bounds = self.parent_space(parent, bounds);
                    }
                }
            }
            path.push(id);
        }
        regions
    }

    pub(super) fn filter_bytes(&self) -> usize {
        let mut retained = 0_usize;
        let mut temporary = 0;
        let mut scratch = 0;
        let mut reads = self.backdrops.iter().peekable();
        for &idx in &self.recorder.filter_layers {
            let id = idx as usize;
            let layer = &self.recorder.layers[id];
            let RecordedLayerKind::Filter { filter_data, .. } = &layer.kind else {
                unreachable!()
            };
            let size = bytes(layer.bbox);
            retained = retained.saturating_add(size);
            if let Some(read) = reads.next_if(|r| r.id == id) {
                temporary = temporary.max(bytes(read.bounds));
            }
            for stage in filter_data.filter.graph.primitives() {
                match stage {
                    FilterPrimitive::GaussianBlur { .. } => scratch = scratch.max(size),
                    FilterPrimitive::DropShadow { .. } | FilterPrimitive::DropShadowOnly { .. } => {
                        scratch = scratch.max(size);
                        temporary = temporary.max(size.saturating_mul(2));
                    }
                    _ => {}
                }
            }
        }
        if !self.backdrops.is_empty() {
            for region in self.prefix_regions() {
                retained = retained.saturating_add(bytes(region.region));
            }
        }
        retained.saturating_add(scratch).saturating_add(temporary)
    }

    // Subsequent reads often have just one newly completed panel.
    // Only composite its tiles into the prefix, preserving the rest.
    fn dirty_region(&self, frame: &Prefix) -> RectU16 {
        let mut dirty = RectU16::INVERTED;
        for node in &frame.pending {
            if !node.draws.is_empty() {
                return frame.region;
            }
            if let Some(child) = node.layer {
                let layer = &self.recorder.layers[child as usize];
                if layer.props.blend_mode.compose != crate::peniko::Compose::SrcOver {
                    return frame.region;
                }
                let rect = match &layer.kind {
                    RecordedLayerKind::Filter { placement, .. } => placement.dest_bbox(),
                    _ => layer.bbox,
                };
                if !rect.is_empty() {
                    dirty.union(rect.snap_to_tile_coordinates());
                }
            }
        }
        dirty.intersect(frame.region)
    }

    pub(super) fn render_ordered<S: Simd, F: FineKernel<S>>(
        &self,
        simd: S,
        paints: &[EncodedPaint],
        resolver: &dyn ImageResolver,
        ctx: &mut FilterContext,
    ) {
        let layers = &self.recorder.layers;
        let root = layers.len();
        let regions = self.prefix_regions();
        let mut stack = vec![Prefix::new(root, regions[root].region)];
        let mut reads = self.backdrops.iter().peekable();
        // Finish a layer before any subsequent sibling can read it. The
        // parent's pending interval ends immediately before entering a child.
        let mut next = vec![0_usize; root + 1];
        for id in 0..=root {
            let depth = layers.get(id).map_or(1, |layer| layer.depth);
            while stack.len() > depth {
                let frame = stack.pop().unwrap();
                let child = frame.id;
                drop(frame);
                if matches!(layers[child].kind, RecordedLayerKind::Filter { .. })
                    && ctx.filter_layer(child).is_none()
                {
                    self.render_filter::<S, F>(simd, paints, resolver, ctx, child);
                }
                stack
                    .last_mut()
                    .unwrap()
                    .add(0..0, Some(child.try_into().unwrap()));
            }
            if id == root {
                break;
            }
            let parent = stack.last_mut().unwrap();
            let nodes = layers
                .get(parent.id)
                .map_or(self.recorder.nodes.as_slice(), |l| l.nodes.as_slice());
            let node = &nodes[next[parent.id]];
            next[parent.id] += 1;
            debug_assert_eq!(
                node.layer.map(|index| index as usize),
                Some(id),
                "layers are recorded in preorder"
            );
            parent.add(node.draws.clone(), None);
            if let Some(read) = reads.next_if(|r| r.id == id) {
                let mut image = Pixmap::new(read.bounds.width(), read.bounds.height());
                let start = stack.len().saturating_sub(read.ancestors.saturating_add(1));
                let mut bounds = read.bounds;
                let mut inputs = Vec::new();
                for frame in stack[start..].iter_mut().rev() {
                    let region = frame.region;
                    let dirty = self.dirty_region(frame);
                    if !dirty.is_empty() {
                        let pixmap = frame
                            .image
                            .get_or_insert_with(|| Pixmap::new(region.width(), region.height()));
                        self.bucket_and_rasterize::<S, F>(
                            simd,
                            &frame.pending,
                            dirty,
                            ctx,
                            (&mut *pixmap).into(),
                            FineRenderParams {
                                scene_size: (dirty.width(), dirty.height()),
                                target_offset: (
                                    i32::from(dirty.x0 - region.x0),
                                    i32::from(dirty.y0 - region.y0),
                                ),
                            },
                            vello_common::TargetInit::SrcOver,
                            true,
                            paints,
                            resolver,
                        );
                    }
                    frame.pending.clear();
                    let local = bounds;
                    if frame.id != root {
                        bounds = self.parent_space(frame.id, bounds);
                    }
                    inputs.push((frame, local));
                }
                for (frame, bounds) in inputs.into_iter().rev() {
                    frame.composite(&mut image, bounds);
                    if regions[frame.id].last_read == id {
                        frame.image = None;
                        frame.region = RectU16::ZERO;
                    }
                }
                let layer = &layers[id];
                let RecordedLayerKind::Filter { filter_data, .. } = &layer.kind else {
                    unreachable!()
                };
                F::filter_layer(
                    &mut image,
                    &filter_data.filter,
                    ctx.scratch(),
                    filter_data.transform,
                );
                let aligned = layer.bbox;
                if aligned != read.bounds {
                    let mut padded = Pixmap::new(aligned.width(), aligned.height());
                    let x = usize::from(read.bounds.x0 - aligned.x0);
                    let y = usize::from(read.bounds.y0 - aligned.y0);
                    for (dst, src) in padded
                        .data_mut()
                        .chunks_exact_mut(usize::from(aligned.width()))
                        .skip(y)
                        .zip(image.data().chunks_exact(usize::from(read.bounds.width())))
                    {
                        dst[x..][..src.len()].copy_from_slice(src);
                    }
                    image = padded;
                }
                ctx.set_layer(id, image);
            }
            stack.push(Prefix::new(id, regions[id].region));
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        Pixmap, RenderContext, RenderSettings, Resources,
        kurbo::Rect,
        peniko::color::palette::css::{BLUE, RED},
    };
    use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive};
    use vello_common::{
        draw::{FillDraw, Layer},
        kurbo::Affine,
    };

    fn invert() -> Filter {
        Filter::from_primitive(FilterPrimitive::ColorMatrix {
            matrix: [
                -1., 0., 0., 0., 1., 0., -1., 0., 0., 1., 0., 0., -1., 0., 1., 0., 0., 0., 1., 0.,
            ],
        })
    }

    #[test]
    fn reads_include_completed_siblings_and_obey_the_source_boundary() {
        let mut ctx = RenderContext::new_with(
            48,
            20,
            RenderSettings {
                num_threads: 0,
                ..RenderSettings::default()
            },
        );
        let mut frame = Pixmap::new(48, 20);
        ctx.fill(FillDraw::new(Rect::new(0., 0., 48., 20.), RED));
        for x in [9., 19.] {
            ctx.push_layer(Layer::default().with_opacity(1.), Affine::IDENTITY);
            ctx.fill_backdrop(
                Rect::new(x, 7., x + 15., 19.),
                Affine::IDENTITY,
                1,
                invert(),
            );
            ctx.pop_layer();
        }
        ctx.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY);
        ctx.fill_backdrop(Rect::new(34., 7., 45., 19.), Affine::IDENTITY, 0, invert());
        ctx.pop_layer();
        ctx.fill(FillDraw::new(Rect::new(15., 10., 17., 13.), BLUE));
        assert!(ctx.filter_memory_bytes() > 0);
        ctx.render(&mut frame, &mut Resources::new());
        let pixel = |x: usize| &frame.data_as_u8_slice()[(11 * 48 + x) * 4..][..4];
        for x in [8, 20, 36] {
            assert_eq!(pixel(x), [255, 0, 0, 255]);
        }
        for x in [10, 32] {
            assert_eq!(pixel(x), [0, 255, 255, 255]);
        }
        assert_eq!(pixel(16), [0, 0, 255, 255]);
        ctx.reset();
        assert_eq!(ctx.filter_memory_bytes(), 0);
    }

    #[test]
    fn disjoint_and_overlapping_reads_advance_the_same_source() {
        let mut ctx = RenderContext::new_with(
            192,
            96,
            RenderSettings {
                num_threads: 0,
                ..RenderSettings::default()
            },
        );
        let mut frame = Pixmap::new(192, 96);
        ctx.fill(FillDraw::new(Rect::new(0., 0., 192., 96.), RED));
        for (x, y) in [(5., 5.), (130., 65.), (140., 70.)] {
            ctx.push_layer(Layer::default().with_opacity(1.), Affine::IDENTITY);
            ctx.fill_backdrop(
                Rect::new(x, y, x + 20., y + 18.),
                Affine::IDENTITY,
                1,
                invert(),
            );
            ctx.pop_layer();
        }
        ctx.render(&mut frame, &mut Resources::new());
        for (x, y) in [(10, 10), (136, 75), (156, 75)] {
            assert_eq!(
                &frame.data_as_u8_slice()[(192 * y + x) * 4..][..4],
                [0, 255, 255, 255]
            );
        }
        assert_eq!(
            &frame.data_as_u8_slice()[(192 * 75 + 145) * 4..][..4],
            [255, 0, 0, 255]
        );
    }

    fn blurred_halves(width: u16, height: u16, sigma: f32, reversed: bool) -> Pixmap {
        let rect = Rect::new(0., 0., f64::from(width), f64::from(height));
        let half = if width > height {
            Rect::new(0., 0., rect.x1 / 2., rect.y1)
        } else {
            Rect::new(0., 0., rect.x1, rect.y1 / 2.)
        };
        let mut ctx = RenderContext::new_with(
            width,
            height,
            RenderSettings {
                num_threads: 0,
                ..Default::default()
            },
        );
        let (background, foreground) = if reversed { (BLUE, RED) } else { (RED, BLUE) };
        ctx.fill(FillDraw::new(rect, background));
        ctx.fill(FillDraw::new(half, foreground));
        let blur = Filter::from_primitive(FilterPrimitive::gaussian_blur(sigma, EdgeMode::Mirror));
        ctx.fill_backdrop(rect, Affine::IDENTITY, 0, blur);
        let mut frame = Pixmap::new(width, height);
        ctx.render(&mut frame, &mut Resources::new());
        frame
    }

    #[test]
    fn mirrored_blur_keeps_its_strength_across_a_power_of_two() {
        // Both panels are almost exactly two standard deviations wide.
        // Rounding up the reduced width without rescaling the kernel would
        // change the edge intensity by more than 25 levels.
        let edge = |width| blurred_halves(width, 16, 128., false).sample(0, 0).r;
        let reference = edge(256);
        assert!(reference.abs_diff(77) <= 5);
        assert!(reference.abs_diff(edge(258)) <= 5);
    }

    #[test]
    fn large_mirrored_blur_preserves_equal_areas_across_odd_levels() {
        // After the first halving, 258 pixels go through 129, 65, 33, ... .
        // Reversing the colors must not favor either end of the sampling rect.
        for (width, height) in [(258, 16), (16, 258)] {
            for reversed in [false, true] {
                let frame = blurred_halves(width, height, 532., reversed);
                for pixel in frame.data() {
                    assert!(
                        pixel.r.abs_diff(128) <= 3 && pixel.b.abs_diff(128) <= 3,
                        "{width}x{height}: {pixel:?}"
                    );
                    assert_eq!((pixel.g, pixel.a), (0, 255));
                }
            }
        }
    }

    #[test]
    fn odd_sample_extents_survive_single_axis_blur() {
        for (x, y) in [(12., 0.), (0., 12.), (14., 9.)] {
            let mut ctx = RenderContext::new_with(
                64,
                32,
                RenderSettings {
                    num_threads: 0,
                    ..Default::default()
                },
            );
            let bounds = Rect::new(4., 1., 55., 30.);
            ctx.fill(FillDraw::new(bounds, RED));
            let blur = Filter::from_primitive(FilterPrimitive::GaussianBlur {
                std_deviation_x: x,
                std_deviation_y: y,
                edge_mode: EdgeMode::Mirror,
            });
            ctx.fill_backdrop(bounds, Affine::IDENTITY, 0, blur);
            let mut frame = Pixmap::new(64, 32);
            ctx.render(&mut frame, &mut Resources::new());
            for &(x, y) in &[(4, 1), (54, 29)] {
                assert_eq!(
                    &frame.data_as_u8_slice()[(y * 64 + x) * 4..][..4],
                    &[255, 0, 0, 255]
                );
            }
        }
    }

    #[test]
    fn mirror_at_the_read_rect_not_the_tile_or_ancestor_clip() {
        let mut ctx = RenderContext::new_with(
            32,
            16,
            RenderSettings {
                num_threads: 0,
                ..RenderSettings::default()
            },
        );
        let mut frame = Pixmap::new(32, 16);
        let bounds = Rect::new(7., 3., 21., 13.);
        ctx.fill(FillDraw::new(bounds, RED));
        let mut filter =
            Filter::from_primitive(FilterPrimitive::gaussian_blur(3., EdgeMode::Mirror));
        let graph = alloc::sync::Arc::make_mut(&mut filter.graph);
        let last = graph.add(invert().graph.primitives()[0].clone(), None);
        graph.set_output(last);
        ctx.fill_backdrop(bounds, Affine::IDENTITY, 0, filter);
        ctx.render(&mut frame, &mut Resources::new());
        let pixel = |x: usize| &frame.data_as_u8_slice()[(8 * 32 + x) * 4..][..4];
        assert_eq!(pixel(6), [0; 4]);
        for x in 7..21 {
            assert_eq!(pixel(x), [0, 255, 255, 255]);
        }
        assert_eq!(pixel(21), [0; 4]);
    }
}

// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

#[cfg(not(feature = "std"))]
use vello_common::kurbo::common::FloatFuncs as _;
use vello_common::pixmap::Pixmap;

// Both pipelines store the inter-layer surface in premultiplied RGBA8. Match
// straight RGBA8 image readback and upload, including quantization per stage.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Channels are clamped before conversion."
)]
pub(super) fn apply(pixmap: &mut Pixmap, matrix: &[f32; 20]) {
    let rows = matrix.as_chunks::<5>().0;
    // Coverage interiors and solid fills often have long constant runs.
    // Reuse a single transformed value without changing per-stage rounding.
    let mut previous = vello_common::color::PremulRgba8::from_u32(0);
    let mut result = previous;
    for pixel in pixmap.data_mut() {
        if *pixel == previous {
            *pixel = result;
            continue;
        }
        let alpha = u16::from(pixel.a);
        if alpha == 0 {
            continue;
        }
        previous = *pixel;
        let straight = |c: u8| {
            let channel = if alpha == 255 {
                u16::from(c)
            } else {
                ((u16::from(c) * 255 + alpha / 2) / alpha).min(255)
            };
            f32::from(channel) / 255.
        };
        let (r, g, b) = (straight(pixel.r), straight(pixel.g), straight(pixel.b));
        let a = f32::from(alpha) / 255.0;
        let channel = |[cr, cg, cb, ca, bias]: [f32; 5]| {
            let value = cr * r + cg * g + cb * b + ca * a + bias;
            if value.is_finite() {
                (value.clamp(0.0, 1.0) * 255.0).round() as u16
            } else {
                0
            }
        };
        let alpha = channel(rows[3]);
        // Match both the SIMD and scalar paths in Pixmap::from_parts.
        let premul = |row| ((channel(row) * alpha + 255) >> 8) as u8;
        pixel.r = premul(rows[0]);
        pixel.g = premul(rows[1]);
        pixel.b = premul(rows[2]);
        pixel.a = alpha as u8;
        result = *pixel;
    }
    pixmap.set_may_have_transparency(true);
}

#[cfg(test)]
mod tests {
    use crate::filter::{ScratchBuffer, filter_highp, filter_lowp};
    use crate::{Pixmap, supports_filter_primitive};
    use vello_common::{
        filter_effects::{Filter, FilterPrimitive},
        kurbo::Affine,
    };

    #[test]
    fn straight_channels_and_alpha_are_clamped_before_premultiplication() {
        let mut matrix = [
            -1., 0., 0., 0., 1., 0., 2., 0., 0., 0., 0., 0., 1., 0., -0.1, 0., 0., 0., 0.5, 0.,
        ];
        let primitive = FilterPrimitive::ColorMatrix { matrix };
        assert!(supports_filter_primitive(&primitive));
        let filter = Filter::from_primitive(primitive);
        for run in [filter_lowp, filter_highp] {
            let mut px = Pixmap::new(4, 1);
            px.data_as_u8_slice_mut()
                .copy_from_slice(&[0, 0, 0, 0, 0, 1, 0, 1, 64, 80, 0, 128, 255, 0, 255, 255]);
            run(
                &filter,
                &mut px,
                &mut ScratchBuffer::new(),
                Affine::IDENTITY,
            );
            assert_eq!(
                px.data_as_u8_slice(),
                &[0, 0, 0, 0, 1, 1, 0, 1, 32, 64, 0, 64, 0, 0, 115, 128]
            );
        }
        matrix[19] = 0.1;
        assert!(!supports_filter_primitive(&FilterPrimitive::ColorMatrix {
            matrix
        }));
        matrix[19] = 0.;
        matrix[3] = f32::INFINITY;
        assert!(!supports_filter_primitive(&FilterPrimitive::ColorMatrix {
            matrix
        }));
    }
}

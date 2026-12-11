//! 3-Tier Double-Buffered Layer Streamer (`async_layer_streamer.py::DoubleBufferedGemma3Streamer`).
//!
//! Tier 1 (`0..gpu_resident_layers`): GPU VRAM resident
//! Tier 2 (`gpu_resident_layers..gpu_resident_layers+cpu_pinned_layers`): Pinned CPU RAM
//! Tier 3 (remainder): On-demand safetensors `pread` streaming

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerPlacementTier {
    GpuResident,
    CpuPinned,
    DiskStreamed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoubleBufferedLayerStreamer {
    pub total_layers: usize,
    pub gpu_resident_layers: usize,
    pub cpu_pinned_layers: usize,
}

impl DoubleBufferedLayerStreamer {
    pub fn new(total_layers: usize, gpu_resident_layers: usize, cpu_pinned_layers: usize) -> Self {
        Self {
            total_layers,
            gpu_resident_layers,
            cpu_pinned_layers,
        }
    }

    pub fn tier_for_layer(&self, layer_idx: usize) -> LayerPlacementTier {
        if layer_idx < self.gpu_resident_layers {
            LayerPlacementTier::GpuResident
        } else if layer_idx < self.gpu_resident_layers + self.cpu_pinned_layers {
            LayerPlacementTier::CpuPinned
        } else {
            LayerPlacementTier::DiskStreamed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eka::{Eka1HybridConfig, Eka1HybridEngine, Eka1Mamba2Block};
    use crate::inkling::Inkling2MiniConfig;
    use crate::safetensors_stream::{dequant_w4a16, pack_w4a16, w4_gemv, Int8RowLinear};

    #[test]
    fn layer_streamer_eka_inkling_and_quantization_invariants() {
        let s = DoubleBufferedLayerStreamer::new(62, 10, 16);
        assert_eq!(s.tier_for_layer(0), LayerPlacementTier::GpuResident);
        assert_eq!(s.tier_for_layer(15), LayerPlacementTier::CpuPinned);
        assert_eq!(s.tier_for_layer(40), LayerPlacementTier::DiskStreamed);

        let eka = Eka1HybridEngine::new(Eka1HybridConfig::default());
        assert_eq!(eka.verify_pattern_counts().unwrap(), (23, 6, 23));

        let mamba = Eka1Mamba2Block::new(4, -0.1, 0.05);
        let mut st = vec![0.0f32; 4];
        let y = mamba.step(&[1.0, 2.0, 3.0, 4.0], &mut st);
        assert!(y[3] > y[0]);

        let sched = Inkling2MiniConfig::unrolled_schedule();
        assert_eq!(sched.len(), 48);

        // W4A16 & INT8 accuracy
        let w: Vec<f32> = (0..16 * 128).map(|i| ((i as f32) * 0.03).sin()).collect();
        let x: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.07).cos()).collect();
        let w4 = pack_w4a16(&w, 16, 128, 128).unwrap();
        let dq = dequant_w4a16(&w4);
        assert_eq!(dq.len(), w.len());
        let y_w4 = w4_gemv(&x, &w4);
        let i8 = Int8RowLinear::from_f32(&w, 16, 128).unwrap();
        let y_i8 = i8.forward_vec(&x);
        for (a, b) in y_w4.iter().zip(y_i8.iter()) {
            assert!((a - b).abs() < 1.5, "w4 vs i8 mismatch: {a} vs {b}");
        }
    }
}

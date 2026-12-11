//! Hierarchical KV Paging (`HiKVP`) and Persistent Knowledge-Graph/Document Memory (`AtlasKV`)
//! (`stoikov-memory`).

pub mod atlas;
pub mod flash_tier;
pub mod hikvp;

pub use atlas::{
    apply_rope_to_atlas_keys, consolidate_kg_triples, format_kg_triples, rectangular_attention,
    AtlasDocumentChunk, AtlasMemoryBank, AtlasTriple, ATLAS_BANK_VERSION,
};
pub use flash_tier::{
    dequant_w2_cold, pack_w2_cold, spawn_lookahead_pread, FlashTierStats, HawkesExpertCache,
    UnitResidency, W2ColdTensor,
};
pub use hikvp::{
    GPULRUPageCache, HiKVPConfig, HiKVPPage, HiKVPStore, HierarchicalKVHeadIndex,
    SharedColdTierStore,
};

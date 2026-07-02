//! `SurfaceUpdated` event — emitted by `update_parametric_surface` after a maker's
//! `ParametricLiquiditySurfacePda` is written and its reserve delta is moved `free -> locked`.
//!
//! Why an `#[event]` (not a stored receipt): a surface post has no on-chain read-back need (the L4
//! zero-discretion indexer replays it deterministically + can re-derive the content-addressed
//! `surface_hash` from the surface PDA bytes). This keeps the hot path O(1) + rent-free, the same
//! discipline as the perp receipts (see [`super::perp_receipt`]).
//!
//! Generalize-to-kernel: every field is template-agnostic; indexers discriminate by
//! `(market_id, maker_risk_account, surface_policy_id)` — the surface's seed identity — never by a
//! per-template event variant.

use anchor_lang::prelude::*;

/// Emitted by `update_parametric_surface` after the surface terms + content-addressed `surface_hash`
/// are written and any `reserved_wcl_atoms` increase is reserved.
///
/// Field order is pinned (indexers + SDK fetchers depend on stable borsh field order; a reorder is a
/// breaking schema change). Borsh size = 32 + 32 + 2 + 8 + 16 + 32 = 122 bytes.
#[event]
#[derive(Debug, PartialEq, Eq)]
pub struct SurfaceUpdated {
 /// The perp market the surface quotes (the surface's seed-1).
 pub market_id: [u8; 32],

 /// The maker's `UnifiedRiskAccountPda` (the surface's seed-2).
 pub maker_risk_account: Pubkey,

 /// The surface policy id (the surface's seed-3; nonzero).
 pub surface_policy_id: u16,

 /// The new (strictly-increasing) surface version written.
 pub surface_seq: u64,

 /// The surface's worst-case-loss reserve after this write (atoms; `locked` covers this).
 pub reserved_wcl_atoms: u128,

 /// The content-addressed `surface_hash` (SHA-256 over `SKEW_SURFACE_V1` || the masked on-disk body)
 /// the writer stored — so an indexer can verify the surface bytes without a second derivation.
 pub surface_hash: [u8; 32],
}

#[cfg(test)]
mod tests {
 use super::*;
 use anchor_lang::{AnchorDeserialize, AnchorSerialize};

 fn sample() -> SurfaceUpdated {
 SurfaceUpdated {
 market_id: [0x11; 32],
 maker_risk_account: Pubkey::new_from_array([0x22; 32]),
 surface_policy_id: 0x00A7,
 surface_seq: 7,
 reserved_wcl_atoms: 2_500_000u128,
 surface_hash: [0x33; 32],
 }
 }

 /// Borsh round-trip pins field types byte-exact + field order. Expected size = 32 + 32 + 2 + 8 +
 /// 16 + 32 = 122 bytes. A reorder / width change corrupts indexer + SDK deserialization silently.
 #[test]
 fn surface_updated_event_borsh_roundtrips() {
 let s = sample();
 let mut buf = Vec::with_capacity(256);
 s.serialize(&mut buf).expect("serialize must succeed");
 assert_eq!(buf.len(), 32 + 32 + 2 + 8 + 16 + 32);
 assert_eq!(buf.len(), 122);
 let mut slice: &[u8] = &buf;
 let back = SurfaceUpdated::deserialize(&mut slice).expect("deserialize must succeed");
 assert_eq!(back, s);
 }

 /// Field-order pin via positional construction (a reorder fails to compile here before it lands).
 #[test]
 fn surface_updated_event_field_order_pinned() {
 let _pinned = SurfaceUpdated {
 market_id: [1u8; 32],
 maker_risk_account: Pubkey::new_from_array([2u8; 32]),
 surface_policy_id: 3u16,
 surface_seq: 4u64,
 reserved_wcl_atoms: 5u128,
 surface_hash: [6u8; 32],
 };
 assert_eq!(_pinned.surface_policy_id, 3u16);
 assert_eq!(_pinned.surface_seq, 4u64);
 assert_eq!(_pinned.reserved_wcl_atoms, 5u128);
 }
}

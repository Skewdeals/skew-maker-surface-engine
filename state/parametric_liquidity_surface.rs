//! ParametricLiquiditySurfacePda — a maker's compact parametric liquidity surface for the
//! Universal Risk Netting + Liquidity Compression Rail.
//!
//! ## What this is
//!
//! Instead of a maker reposting many limit orders, an MM posts ONE compact "surface" — a parametric
//! quote (`mid_tick` ± spreads, a `slope_bps` depth ramp, an `inventory_skew_bps`, size/notional caps)
//! that `settle_perp_batch_lc` materializes into bounded virtual buckets via range-add ONLY
//! for the residual side that survives user-user payoff netting. This PDA is the durable, L4-replay
//! record of ONE maker's surface for ONE perp market under ONE `surface_policy_id`.
//!
//! In the surface is WRITTEN (`update_parametric_surface`, disc 0x007D, LIVE O(1)) but its
//! consumer `settle_perp_batch_lc` (disc 0x007E) is fail-closed DORMANT — no fund path is armed until
//! F.2 activates it byte-FROZEN against this layout. The netting law the consumer relies on
//! (`WCL(Σf) ≤ ΣWCL(f)`) is proven first in `spec/solvency_z3_liquidity_compression.py`.
//!
//! ## surface_hash — the maximally-paranoid content-address (owner-delegated; design-lock §2)
//!
//! `surface_hash` is a domain-separated SHA-256 over the surface's IMMUTABLE economic terms. The
//! drift-proof choice is to hash the ACTUAL on-disk Pod bytes (with the mutable/self ranges masked to
//! zero), NOT a re-serialized field tuple — so there is no separate serialization that can ever drift
//! from storage (strictly stronger than the FEE-1 `fee_policy_hash`, which re-serializes a tuple). See
//! [`compute_surface_hash`]. The writer recomputes it after every term write (so `stored_hash ≡
//! H(stored terms)` always holds); the F.2 consumer re-derives it byte-identically and asserts equality
//! (a tripwire firing if any path mutates a committed term out-of-band). `surface_seq` and `expire_slot`
//! are INSIDE the preimage, so the hash double-binds version + freshness.
//!
//! The mask excludes exactly the four NON-committed ranges: the `surface_hash` field itself (cannot hash
//! itself), `filled_epoch_lots` (mutable per-fill accounting), `status` (mutable lifecycle), and `bump`
//! (PDA infra, not economic intent). The mask offsets are LAYOUT-DERIVED (pinned == `offset_of!` by the
//! tests), so the mask cannot drift independently of the layout.
//!
//! ## Generalize-to-kernel
//!
//! This is the rolling-epoch maker-quote specialization of the SAME WCL kernel: the surface advertises
//! liquidity but is never a right to create unfunded exposure (the maker reserves `reserved_wcl_atoms`
//! against its own `free_collateral`). Nothing here branches on any single template; a future template
//! family that wants parametric maker quotes reuses this layout + [`compute_surface_hash`] verbatim.
//!
//! Zero-copy Pod (9-PDA Pod-train discipline; identical discipline to `RiskEpochPda` /
//! `BackstopVaultPda`): `#[account(zero_copy(unsafe))]` (Anchor 1.0.2 auto Pod/Zeroable/Copy/Clone) +
//! explicit `#[repr(C, packed)]` (pins byte offsets to the cross-language Python `struct.pack` mirror).
//! `u128` `Atoms` / `Slot` / `SignedTick` newtypes MUST be accessed via `core::ptr::read_unaligned` /
//! `write_unaligned` in handlers (UB otherwise under `packed`).
//!
//! SPACE invariant: **218 bytes = 8 Anchor discriminator + 210 body** — Python-verified (plan-time
//! byte-lock, owner-ratified AskUserQuestion 2026-06-14), pinned by the offset tests below AND the
//! cross-language byte-equality spec `spec/byte_equality_parametric_surface.py` (Z3) +
//! `proofs/parametric_surface_pod_invariant.rs` (Kani).

use anchor_lang::prelude::*;
use sha2::{Digest, Sha256};

// `#[repr(C, packed)]` field access requires align 1 for the Pubkey / newtype fields.
const _: () = assert!(
 core::mem::align_of::<anchor_lang::prelude::Pubkey>() == 1
 && core::mem::size_of::<anchor_lang::prelude::Pubkey>() == 32,
 "ParametricLiquiditySurfacePda Pod-train parity requires align_of::<Pubkey>()==1 AND size==32"
);
const _: () = assert!(
 core::mem::size_of::<crate::types::Atoms>() == 16,
 "ParametricLiquiditySurfacePda Atoms fields (repr(transparent) u128) must be 16 bytes"
);
const _: () = assert!(
 core::mem::size_of::<crate::types::Slot>() == 8,
 "ParametricLiquiditySurfacePda Slot newtype must be 8 bytes"
);
const _: () = assert!(
 core::mem::size_of::<crate::types::SignedTick>() == 4,
 "ParametricLiquiditySurfacePda SignedTick newtype must be 4 bytes"
);

// ============================================================================
// ParametricSurfaceStatus enum (0 = Uninit / 1 = Active / 2 = Expired / 3 = Cancelled / 4 = Released)
// ============================================================================

/// Lifecycle status of a parametric liquidity surface — `#[repr(u8)]` single discriminant byte
/// (Pod-stored as `u8`). Zeroable default = `Uninit` (0); `update_parametric_surface` sets `Active`;
/// the F.2 consumer / a maker cancel may set `Expired` / `Cancelled`. Mirrors
/// [`crate::state::risk_epoch::RiskEpochStatus`]. EXCLUDED from the [`compute_surface_hash`] preimage
/// (a mutable lifecycle field).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParametricSurfaceStatus {
 /// All-zero account body: not yet initialized.
 Uninit = 0,
 /// Live surface: the maker's quote is materializable at settle (subject to expiry + the gates).
 Active = 1,
 /// Surface past `expire_slot` (terminal-ish; the F.2 consumer ignores it).
 Expired = 2,
 /// Maker-cancelled surface (terminal; the F.2 consumer ignores it).
 Cancelled = 3,
 /// The surface's `reserved_wcl_atoms` was returned to the maker by `release_surface_reserve`
 /// (0x0080) after its fills were folded — TERMINAL. `update_parametric_surface` REFUSES to re-activate a
 /// `Released` surface (else unbacked maker depth next batch). EXCLUDED from the `surface_hash` preimage
 /// (a mutable lifecycle byte), so adding it does NOT change any committed content-address.
 Released = 4,
}

impl From<ParametricSurfaceStatus> for u8 {
 fn from(s: ParametricSurfaceStatus) -> u8 {
 s as u8
 }
}

impl TryFrom<u8> for ParametricSurfaceStatus {
 type Error = InvalidParametricSurfaceStatusByte;
 fn try_from(
 b: u8,
) -> core::result::Result<ParametricSurfaceStatus, InvalidParametricSurfaceStatusByte> {
 match b {
 0 => Ok(ParametricSurfaceStatus::Uninit),
 1 => Ok(ParametricSurfaceStatus::Active),
 2 => Ok(ParametricSurfaceStatus::Expired),
 3 => Ok(ParametricSurfaceStatus::Cancelled),
 4 => Ok(ParametricSurfaceStatus::Released),
 other => Err(InvalidParametricSurfaceStatusByte(other)),
 }
 }
}

/// Returned by [`TryFrom<u8> for ParametricSurfaceStatus`] when the on-disk byte is not `0..=3` —
/// fail-closed (a corrupted/forged status byte is rejected).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidParametricSurfaceStatusByte(pub u8);

impl core::fmt::Display for InvalidParametricSurfaceStatusByte {
 fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
 write!(
 f,
 "invalid ParametricSurfaceStatus discriminant byte: {} (expected 0..=4)",
 self.0
)
 }
}

/// Anchor discriminator byte count (sha256("account:ParametricLiquiditySurfacePda")[..8]).
pub const PARAMETRIC_SURFACE_DISCRIMINATOR_LEN: usize = 8;

/// Pod body length (bytes). Python-verified (plan-time byte-lock; owner-ratified 2026-06-14).
pub const PARAMETRIC_SURFACE_BODY_LEN: usize = 210;

/// Total rent-relevant account size = 8 (Anchor discriminator) + 210 (Pod body) = 218. Python-verified;
/// pinned by the offset tests + `spec/byte_equality_parametric_surface.py`.
pub const PARAMETRIC_SURFACE_PDA_SPACE: usize =
 PARAMETRIC_SURFACE_DISCRIMINATOR_LEN + PARAMETRIC_SURFACE_BODY_LEN;

/// Domain tag for [`compute_surface_hash`] — prevents cross-protocol / cross-hash collision
/// (collision-audited 2026-06-14 vs the existing 14 `SKEW_*_V1` tags; 15 bytes).
pub const SURFACE_HASH_DOMAIN: &[u8] = b"SKEW_SURFACE_V1";

/// The reserved-zero sentinel for `surface_policy_id`: `0` is the legacy standalone-WCL marker
/// (`maker_surface_policy_id == 0` ⇒ no surface, byte-identical S13/WCC path). A real surface MUST be
/// nonzero. Mirrors `MAKER_SURFACE_POLICY_ID_RESERVED` in `derive_epoch_band.rs`.
pub const SURFACE_POLICY_ID_RESERVED: u16 = 0;

/// Valid `side_mask` bits: bit0 = bid side, bit1 = ask side. Bits 2..=7 are reserved-zero (fail-closed).
pub const SIDE_MASK_BID: u8 = 0b0000_0001;
/// `side_mask` ask bit.
pub const SIDE_MASK_ASK: u8 = 0b0000_0010;
/// All currently-defined `side_mask` bits (reserved bits beyond this are fail-closed in F.1; F.2 may
/// widen the valid set — a gate change, NOT a byte change).
pub const SIDE_MASK_VALID_BITS: u8 = SIDE_MASK_BID | SIDE_MASK_ASK;

/// All currently-defined `reduce_only_mask` bits: bit0 = long-reduce-only, bit1 = short-reduce-only.
/// Reserved bits beyond this are fail-closed in F.1 (F.2 owns the surface-level reduce_only semantics —
/// S14b-C D4 — and may widen the valid set as a gate change, NOT a byte change).
pub const REDUCE_ONLY_MASK_VALID_BITS: u8 = 0b0000_0011;

// --- surface_hash preimage mask (LAYOUT-DERIVED; the four NON-committed ranges; design-lock §2) ----
// Each (offset, len) is asserted == `offset_of!` / field width by `layout_tests` below, so the mask
// cannot drift independently of the §1 layout.
const MASK_SURFACE_HASH_OFF: usize = 64;
const MASK_SURFACE_HASH_LEN: usize = 32;
const MASK_FILLED_EPOCH_LOTS_OFF: usize = 168;
const MASK_FILLED_EPOCH_LOTS_LEN: usize = 8;
const MASK_STATUS_OFF: usize = 208;
const MASK_BUMP_OFF: usize = 209;

#[account(zero_copy(unsafe))]
#[repr(C, packed)]
pub struct ParametricLiquiditySurfacePda {
 /// @0 The maker's `UnifiedRiskAccountPda` (= PDA seed-2; the surface owner whose collateral backs
 /// the quote). COMMITTED (in the `surface_hash` preimage).
 pub maker_risk_account: Pubkey,

 /// @32 The perp market this surface quotes (= PDA seed-1). COMMITTED.
 pub market_id: [u8; 32],

 /// @64 [`compute_surface_hash`] content-address of the immutable terms (design-lock §2). EXCLUDED
 /// from its own preimage (masked to zero before hashing).
 pub surface_hash: [u8; 32],

 /// @96 Max quote-side notional the surface will fill this epoch (`Atoms` = repr(transparent) u128).
 /// COMMITTED.
 pub max_quote_atoms: crate::types::Atoms,

 /// @112 The collateral the maker commits as backing for the surface (`Atoms`). COMMITTED.
 pub collateral_commitment_atoms: crate::types::Atoms,

 /// @128 The worst-case-loss reserve the surface holds against the maker's `free_collateral`
 /// (`Atoms`); the F.2 fill is bounded by capacity derived from this (T-RESIDUAL-FILL-BOUNDED).
 /// COMMITTED.
 pub reserved_wcl_atoms: crate::types::Atoms,

 /// @144 Monotone strictly-increasing surface version (`u64`). A stale/equal seq is rejected by the
 /// writer (anti-replay); also bound INTO `surface_hash`. COMMITTED.
 pub surface_seq: u64,

 /// @152 Max base-lot fill the surface offers this epoch (`u64`). COMMITTED.
 pub max_base_lots: u64,

 /// @160 Minimum fill granularity (`u64`; `min_fill_lots <= max_base_lots`). COMMITTED.
 pub min_fill_lots: u64,

 /// @168 Base lots filled against the surface this epoch (`u64`). MUTABLE per-fill accounting (the
 /// F.2 odometer, `<= max_base_lots`). EXCLUDED from the `surface_hash` preimage.
 pub filled_epoch_lots: u64,

 /// @176 Slot after which the surface is stale (`Slot` = repr(transparent) u64). COMMITTED.
 pub expire_slot: crate::types::Slot,

 /// @184 Surface mid tick (`SignedTick` = repr(transparent) i32; the price lattice is signed).
 /// COMMITTED.
 pub mid_tick: crate::types::SignedTick,

 /// @188 Bid-side spread in ticks (`u32`, non-negative distance below `mid_tick`). COMMITTED.
 pub bid_spread_ticks: u32,

 /// @192 Ask-side spread in ticks (`u32`, above `mid_tick`). COMMITTED.
 pub ask_spread_ticks: u32,

 /// @196 Depth-ramp slope in basis points (`u32`; the per-segment quantity decay). COMMITTED.
 pub slope_bps: u32,

 /// @200 Inventory skew in basis points (`i32`, SIGNED; shifts the quote vs maker inventory).
 /// COMMITTED.
 pub inventory_skew_bps: i32,

 /// @204 Surface policy id (`u16`; = PDA seed-3, the `maker_surface_policy_id` the account is
 /// admitted under). Nonzero (0 is the legacy sentinel). COMMITTED.
 pub surface_policy_id: u16,

 /// @206 Side bitmask (`u8`; [`SIDE_MASK_BID`] | [`SIDE_MASK_ASK`]; reserved bits fail-closed).
 /// COMMITTED.
 pub side_mask: u8,

 /// @207 Reduce-only bitmask (`u8`; F.2 owns the semantics, S14b-C D4; reserved bits fail-closed).
 /// COMMITTED.
 pub reduce_only_mask: u8,

 /// @208 [`ParametricSurfaceStatus`] discriminant byte. MUTABLE lifecycle. EXCLUDED from the
 /// `surface_hash` preimage.
 pub status: u8,

 /// @209 Cached PDA bump (`[SEED_LABEL_PARAMETRIC_SURFACE, market_id, maker_risk_account,
 /// surface_policy_id_le]`). PDA infra. EXCLUDED from the `surface_hash` preimage.
 pub bump: u8,
}

/// PURE `surface_hash` content-address (design-lock §2) — the maximally-paranoid, zero-drift binding.
///
/// Hashes the surface's ACTUAL on-disk Pod body bytes (so no re-serialization can ever drift from
/// storage), with exactly the four NON-committed ranges zeroed by a layout-derived mask —
/// `surface_hash`@64..96 (cannot hash itself), `filled_epoch_lots`@168..176 (mutable per-fill
/// accounting), `status`@208 (mutable lifecycle), `bump`@209 (PDA infra) — then
/// `SHA-256(SKEW_SURFACE_V1 || masked_body)`.
///
/// The writer (`update_parametric_surface`) calls this AFTER writing all terms and stores the result;
/// the F.2 consumer re-derives it byte-identically and asserts equality (fail-closed). The Python
/// oracle `spec/byte_equality_parametric_surface.py::surface_hash_reference` mirrors this EXACTLY, and
/// a 3-lane digest-parity test pins Rust ∧ Python ∧ TS.
///
/// Generalize-to-kernel: the masked-on-disk content-address is a template-agnostic integrity primitive.
#[inline]
pub fn compute_surface_hash(surface: &ParametricLiquiditySurfacePda) -> [u8; 32] {
 let mut body = [0u8; PARAMETRIC_SURFACE_BODY_LEN];
 body.copy_from_slice(anchor_lang::__private::bytemuck::bytes_of(surface));
 let masked = surface_hash_preimage(&body);
 let mut hasher = Sha256::new();
 hasher.update(SURFACE_HASH_DOMAIN);
 hasher.update(masked);
 hasher.finalize().into()
}

/// PURE masked preimage (the design-§2 mask step; SHA-256-FREE so Kani can prove it symbolically) —
/// the on-disk body with EXACTLY the four NON-committed ranges zeroed by the layout-derived mask:
/// `surface_hash`@64..96 (self), `filled_epoch_lots`@168..176 (mutable), `status`@208, `bump`@209.
/// [`compute_surface_hash`] is `SHA-256(SKEW_SURFACE_V1 || surface_hash_preimage(body))`.
///
/// `proofs/parametric_surface_pod_invariant.rs` proves: `out[i] == 0` for `i` in a mask range and
/// `out[i] == body[i]` otherwise; hence two bodies equal outside the mask have an IDENTICAL preimage
/// (so an identical hash — masked-field flips never change surface_hash), and a flip at any COMMITTED
/// byte changes the preimage (so a different hash, under SHA-256 collision-resistance — the only
/// non-Kani assumption). The hash distinctness for DIFFERENT committed terms is the cryptographic
/// property of SHA-256, not a Kani target.
#[inline]
pub fn surface_hash_preimage(
 body: &[u8; PARAMETRIC_SURFACE_BODY_LEN],
) -> [u8; PARAMETRIC_SURFACE_BODY_LEN] {
 let mut masked = *body;
 masked[MASK_SURFACE_HASH_OFF..MASK_SURFACE_HASH_OFF + MASK_SURFACE_HASH_LEN].fill(0);
 masked[MASK_FILLED_EPOCH_LOTS_OFF..MASK_FILLED_EPOCH_LOTS_OFF + MASK_FILLED_EPOCH_LOTS_LEN]
 .fill(0);
 masked[MASK_STATUS_OFF] = 0;
 masked[MASK_BUMP_OFF] = 0;
 masked
}

/// Whether body byte `i` is in a NON-committed (masked) range — the layout-derived mask predicate.
/// Pure + `const`-friendly; the Kani harness uses it as the INDEPENDENT oracle for the mask proof.
#[inline]
pub fn surface_hash_byte_is_masked(i: usize) -> bool {
 (MASK_SURFACE_HASH_OFF..MASK_SURFACE_HASH_OFF + MASK_SURFACE_HASH_LEN).contains(&i)
 || (MASK_FILLED_EPOCH_LOTS_OFF..MASK_FILLED_EPOCH_LOTS_OFF + MASK_FILLED_EPOCH_LOTS_LEN)
 .contains(&i)
 || i == MASK_STATUS_OFF
 || i == MASK_BUMP_OFF
}

/// PURE `side_mask` validity (fail-closed): at least one of bid/ask, and no reserved bit set.
#[inline]
pub fn side_mask_is_valid(side_mask: u8) -> bool {
 side_mask != 0 && (side_mask & !SIDE_MASK_VALID_BITS) == 0
}

/// PURE `reduce_only_mask` validity (fail-closed): no reserved bit set (an all-zero mask = no
/// reduce-only constraint is valid).
#[inline]
pub fn reduce_only_mask_is_valid(reduce_only_mask: u8) -> bool {
 (reduce_only_mask & !REDUCE_ONLY_MASK_VALID_BITS) == 0
}

#[cfg(test)]
mod layout_tests {
 use super::*;
 use core::mem::{align_of, offset_of, size_of};

 /// Pod byte layout LOCKED to the Python-verified field-width table
 /// (`spec/byte_equality_parametric_surface.py`; owner-ratified 218 B). Any reorder/width/pad change
 /// breaks this test AND the cross-language byte-equality spec — drift is structurally impossible.
 #[test]
 fn parametric_surface_pda_layout_locked() {
 assert_eq!(
 align_of::<ParametricLiquiditySurfacePda>(),
 1,
 "repr(C,packed) => align 1"
);
 assert_eq!(
 size_of::<ParametricLiquiditySurfacePda>(),
 210,
 "body = 210 bytes (Python-verified; owner-ratified)"
);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, maker_risk_account),
 0
);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, market_id), 32);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, surface_hash), 64);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, max_quote_atoms),
 96
);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, collateral_commitment_atoms),
 112
);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, reserved_wcl_atoms),
 128
);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, surface_seq), 144);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, max_base_lots),
 152
);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, min_fill_lots),
 160
);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, filled_epoch_lots),
 168
);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, expire_slot), 176);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, mid_tick), 184);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, bid_spread_ticks),
 188
);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, ask_spread_ticks),
 192
);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, slope_bps), 196);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, inventory_skew_bps),
 200
);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, surface_policy_id),
 204
);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, side_mask), 206);
 assert_eq!(
 offset_of!(ParametricLiquiditySurfacePda, reduce_only_mask),
 207
);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, status), 208);
 assert_eq!(offset_of!(ParametricLiquiditySurfacePda, bump), 209);
 assert_eq!(PARAMETRIC_SURFACE_PDA_SPACE, 218, "8 disc + 210 body");
 }

 /// The `surface_hash` mask consts are LAYOUT-DERIVED: each == the actual `offset_of!` / field width.
 /// This is what makes [`compute_surface_hash`] unable to drift independently of the layout (§2).
 #[test]
 fn surface_hash_mask_is_layout_derived() {
 assert_eq!(
 MASK_SURFACE_HASH_OFF,
 offset_of!(ParametricLiquiditySurfacePda, surface_hash)
);
 assert_eq!(MASK_SURFACE_HASH_LEN, 32);
 assert_eq!(
 MASK_FILLED_EPOCH_LOTS_OFF,
 offset_of!(ParametricLiquiditySurfacePda, filled_epoch_lots)
);
 assert_eq!(MASK_FILLED_EPOCH_LOTS_LEN, size_of::<u64>());
 assert_eq!(
 MASK_STATUS_OFF,
 offset_of!(ParametricLiquiditySurfacePda, status)
);
 assert_eq!(
 MASK_BUMP_OFF,
 offset_of!(ParametricLiquiditySurfacePda, bump)
);
 }

 #[test]
 fn parametric_surface_pda_anchor_discriminator_is_eight_bytes() {
 assert_eq!(ParametricLiquiditySurfacePda::DISCRIMINATOR.len(), 8);
 assert_eq!(
 PARAMETRIC_SURFACE_DISCRIMINATOR_LEN,
 ParametricLiquiditySurfacePda::DISCRIMINATOR.len()
);
 assert_eq!(
 PARAMETRIC_SURFACE_PDA_SPACE,
 ParametricLiquiditySurfacePda::DISCRIMINATOR.len() + 210
);
 }

 #[test]
 fn parametric_surface_status_byte_roundtrip_and_fail_closed() {
 for (b, s) in [
 (0u8, ParametricSurfaceStatus::Uninit),
 (1u8, ParametricSurfaceStatus::Active),
 (2u8, ParametricSurfaceStatus::Expired),
 (3u8, ParametricSurfaceStatus::Cancelled),
 (4u8, ParametricSurfaceStatus::Released),
 ] {
 assert_eq!(u8::from(s), b);
 assert_eq!(ParametricSurfaceStatus::try_from(b), Ok(s));
 }
 for bad in 5u8..=255 {
 assert_eq!(
 ParametricSurfaceStatus::try_from(bad),
 Err(InvalidParametricSurfaceStatusByte(bad))
);
 }
 }

 fn sample() -> ParametricLiquiditySurfacePda {
 ParametricLiquiditySurfacePda {
 maker_risk_account: Pubkey::new_from_array([0x41; 32]),
 market_id: [0x42; 32],
 surface_hash: [0; 32],
 max_quote_atoms: crate::types::Atoms(9_000_000),
 collateral_commitment_atoms: crate::types::Atoms(4_000_000),
 reserved_wcl_atoms: crate::types::Atoms(2_500_000),
 surface_seq: 7,
 max_base_lots: 1_000,
 min_fill_lots: 10,
 filled_epoch_lots: 0,
 expire_slot: crate::types::Slot(5_000),
 mid_tick: crate::types::SignedTick(-13),
 bid_spread_ticks: 3,
 ask_spread_ticks: 4,
 slope_bps: 250,
 inventory_skew_bps: -75,
 surface_policy_id: 0x00A7,
 side_mask: SIDE_MASK_VALID_BITS,
 reduce_only_mask: 0,
 status: u8::from(ParametricSurfaceStatus::Active),
 bump: 254,
 }
 }

 #[test]
 fn parametric_surface_pda_pod_round_trip() {
 let s = sample();
 let bytes: &[u8] = anchor_lang::__private::bytemuck::bytes_of(&s);
 assert_eq!(bytes.len(), 210);
 let back: &ParametricLiquiditySurfacePda =
 anchor_lang::__private::bytemuck::from_bytes(bytes);
 assert_eq!(back.maker_risk_account, s.maker_risk_account);
 assert_eq!(back.market_id, s.market_id);
 let seq: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.surface_seq)) };
 assert_eq!(seq, 7);
 let mq: crate::types::Atoms =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.max_quote_atoms)) };
 assert_eq!(mq, crate::types::Atoms(9_000_000));
 let mid: crate::types::SignedTick =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.mid_tick)) };
 assert_eq!(mid, crate::types::SignedTick(-13));
 let skew: i32 =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.inventory_skew_bps)) };
 assert_eq!(skew, -75);
 }

 #[test]
 fn parametric_surface_pda_zeroable_defaults() {
 let s: ParametricLiquiditySurfacePda = anchor_lang::__private::bytemuck::Zeroable::zeroed();
 assert_eq!(s.status, u8::from(ParametricSurfaceStatus::Uninit));
 assert_eq!(s.market_id, [0u8; 32]);
 assert_eq!(s.surface_hash, [0u8; 32]);
 let bytes: &[u8] = anchor_lang::__private::bytemuck::bytes_of(&s);
 assert_eq!(bytes.len(), 210);
 assert!(bytes.iter().all(|&b| b == 0));
 }

 /// LE wire pin for `surface_seq` (u64) at offset 144.
 #[test]
 fn parametric_surface_pda_surface_seq_wire_bytes_are_little_endian() {
 let mut s: ParametricLiquiditySurfacePda =
 anchor_lang::__private::bytemuck::Zeroable::zeroed();
 s.surface_seq = 0x0123_4567_89AB_CDEF;
 let bytes: &[u8] = anchor_lang::__private::bytemuck::bytes_of(&s);
 assert_eq!(
 &bytes[144..152],
 &[0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01]
);
 }

 /// LE two's-complement wire pin for the signed `mid_tick` (i32) @184 and `inventory_skew_bps` @200.
 #[test]
 fn parametric_surface_pda_signed_fields_wire_bytes() {
 let mut s: ParametricLiquiditySurfacePda =
 anchor_lang::__private::bytemuck::Zeroable::zeroed();
 s.mid_tick = crate::types::SignedTick(-2); // 0xFFFFFFFE LE
 s.inventory_skew_bps = -2;
 let bytes: &[u8] = anchor_lang::__private::bytemuck::bytes_of(&s);
 assert_eq!(&bytes[184..188], &[0xFE, 0xFF, 0xFF, 0xFF]);
 assert_eq!(&bytes[200..204], &[0xFE, 0xFF, 0xFF, 0xFF]);
 }

 /// surface_hash determinism + the mask semantics: a 1-bit flip in a COMMITTED field changes the
 /// hash; a flip in any MASKED field (filled_epoch_lots/status/bump/surface_hash) does NOT.
 #[test]
 fn surface_hash_commits_terms_excludes_mutable() {
 let s = sample();
 let h0 = compute_surface_hash(&s);

 // committed term flip -> different hash
 let mut s_term = s;
 s_term.surface_seq = s.surface_seq + 1;
 assert_ne!(compute_surface_hash(&s_term), h0, "seq is committed");
 let mut s_mid = s;
 s_mid.mid_tick = crate::types::SignedTick(0);
 assert_ne!(compute_surface_hash(&s_mid), h0, "mid_tick is committed");

 // masked field flips -> SAME hash
 let mut s_fill = s;
 s_fill.filled_epoch_lots = 999;
 assert_eq!(
 compute_surface_hash(&s_fill),
 h0,
 "filled_epoch_lots is excluded"
);
 let mut s_status = s;
 s_status.status = u8::from(ParametricSurfaceStatus::Cancelled);
 assert_eq!(compute_surface_hash(&s_status), h0, "status is excluded");
 let mut s_bump = s;
 s_bump.bump = 7;
 assert_eq!(compute_surface_hash(&s_bump), h0, "bump is excluded");
 let mut s_self = s;
 s_self.surface_hash = [0xAB; 32];
 assert_eq!(
 compute_surface_hash(&s_self),
 h0,
 "surface_hash excludes itself"
);
 }

 #[test]
 fn surface_hash_domain_is_collision_free_len() {
 assert_eq!(SURFACE_HASH_DOMAIN, b"SKEW_SURFACE_V1");
 assert_eq!(SURFACE_HASH_DOMAIN.len(), 15);
 }

 #[test]
 fn mask_validity_fail_closed() {
 // side_mask: at least one side, no reserved bit
 assert!(side_mask_is_valid(SIDE_MASK_BID));
 assert!(side_mask_is_valid(SIDE_MASK_ASK));
 assert!(side_mask_is_valid(SIDE_MASK_VALID_BITS));
 assert!(!side_mask_is_valid(0), "no side is invalid");
 assert!(!side_mask_is_valid(0b0000_0100), "reserved bit set");
 assert!(!side_mask_is_valid(0xFF));
 // reduce_only_mask: zero ok, reserved bits fail-closed
 assert!(reduce_only_mask_is_valid(0));
 assert!(reduce_only_mask_is_valid(REDUCE_ONLY_MASK_VALID_BITS));
 assert!(!reduce_only_mask_is_valid(0b0000_0100));
 assert!(!reduce_only_mask_is_valid(0xFF));
 }
}

//! `SurfaceFillReceiptPda` — the per-(market_id, batch_slot, surface) RECEIPT-AT-SETTLE record of ONE
//! maker surface's cleared share for a RollingPerp liquidity-compression batch.
//!
//! (Universal Risk Netting + Liquidity Compression Rail).
//! Authority: `docs/ops/` §14.7 (D3 = RECEIPT-AT-SETTLE) + §14.9
//! (PRE-LOCKED layout) + `docs/ops/` §12 (the F.2b backlog).
//!
//! ## Why a receipt (D3 = RECEIPT-AT-SETTLE)
//!
//! `settle_perp_batch_lc` (0x007E, F.2) computes each maker surface's per-(surface,batch) cleared share
//! at the uniform clearing tick `pc1`, but folds NO position and moves NO funds (Q2=A). The maker fold
//! (`apply_surface_fill`, 0x007F) and the reserve release (`release_surface_reserve`, 0x0080) are the
//! F.2b sibling legs. "Replay-to-fold" is NOT a pure function of frozen state — re-deriving the share
//! re-runs the settle compute, which reads `Clock::get()` and gates on `surf_expire` / `surface_seq`; a
//! surface that expires / is Cancelled / re-posts (new `surface_seq`, `filled_epoch_lots := 0`) BETWEEN
//! settle and fold yields a DIFFERENT share ⇒ the maker side ≠ the user side ⇒ Σf≠0. So F.2b re-opens
//! settle (a 2nd owner-blessed additive un-freeze — the EP precedent) to WRITE the frozen share
//! (`share_lots`, `fill_side`, `pc1`) into THIS account at settle time, created Anchor `init`
//! (create-or-die). The fold then READS the frozen share ⇒ O(1), deterministic, replay-safe.
//!
//! ## The fold direction (`fill_side`) — the F.2b byte-lock correction (this session)
//!
//! The maker fold folds `share_lots` into the maker `PerpPositionPda` as a SIGNED delta, so it needs the
//! maker's direction. That direction is the BATCH-level residual-fill side (`settle_perp_batch_lc.rs`
//! `fill_side`, computed at settle from `total_demand` vs `total_supply` over ALL user orders) — NOT
//! recoverable O(1) at fold time, and NOT stored on `BatchResultPda` (which holds only `pc_tick` /
//! `matched_volume` / `order_count`). So it is persisted HERE as a typed [`SurfaceFillSide`]:
//! - `Bid` (0) ⇒ surfaces BUY into excess supply ⇒ the maker goes LONG (`signed_fill = +share_lots`),
//! - `Ask` (1) ⇒ surfaces SELL into excess demand ⇒ the maker goes SHORT (`signed_fill = −share_lots`).
//!
//! The numeric convention matches `matching::{SIDE_BID, SIDE_ASK}` (cross-checked at the F.2b handler /
//! integration lane; this module pins the 0/1 literals).
//!
//! ## 3-state latch (the fold-once + release-ordered discipline)
//! - settle (0x007E): Anchor `init` + `status := Settled` (`share_lots` / `fill_side` / `pc1` /
//! `surface_seq` provenance written),
//! - fold (0x007F): require `Settled` → set `Folded` (a 2nd fold sees `Folded ≠ Settled` ⇒ rejected —
//! no double-fold mints unbacked maker OI),
//! - release (0x0080): require `Folded` (the receipt stays `Folded`; the release's OWN idempotency is
//! the SURFACE's `Released` status — `update_parametric_surface` refuses to re-activate a `Released`
//! surface, and a 2nd release sees the surface already `Released` ⇒ rejected).
//!
//! [`SurfaceFillReceiptStatus::try_from`] is fail-closed on a forged byte; the Zeroable default = `Uninit`.
//!
//! Custody: holds NO tokens. The fund moves are the maker `free ⇄ locked` ledger deltas in the fold /
//! release handlers (CHOICE-1: the fold MINTS `pos.reserved` from `free`; the release returns the
//! surface's `reserved_wcl_atoms` WHOLE). L4 rent discipline (rent payer = the settle cranker).
//!
//! Zero-copy Pod (9-PDA Pod-train discipline; identical shape rules to `BatchEpochBindPda` /
//! `PerpFeeReceiptPda`): `#[account(zero_copy(unsafe))]` (Anchor 1.0.2 auto Pod/Zeroable/Copy/Clone) +
//! explicit `#[repr(C, packed)]` (the C layout pins byte offsets to the cross-language Python
//! `struct.pack` mirror; a Rust layout would permit field reordering = drift). The `surface` `Pubkey` +
//! the multi-byte `u64` / `u32` fields under `#[repr(packed)]` (align > 1) MUST be accessed via
//! `core::ptr::{read_unaligned, write_unaligned}` in handlers (UB otherwise); the `[u8;32]` + the three
//! trailing `u8` fields are align 1.
//!
//! SPACE invariant: **103 bytes = 8 Anchor discriminator + 95 body** — Python-verified
//! (`spec/byte_equality_surface_fill_receipt.py`), pinned by the offset tests below.

use anchor_lang::prelude::*;

// `#[repr(C, packed)]` field access of `surface` (`Pubkey`) is well-defined ONLY if
// `align_of::<Pubkey>() == 1` (else a `&raw` read of `surface` would be misaligned). The const assert
// trips the build if a future crate version drifts the alignment or size.
const _: () = assert!(
 core::mem::align_of::<anchor_lang::prelude::Pubkey>() == 1
 && core::mem::size_of::<anchor_lang::prelude::Pubkey>() == 32,
 "SurfaceFillReceiptPda field access under #[repr(C, packed)] requires \
 align_of::<Pubkey>() == 1 AND size_of::<Pubkey>() == 32"
);

// ============================================================================
// SurfaceFillSide enum (0 = Bid / 1 = Ask) — the maker fold direction
// ============================================================================

/// The residual-fill side the surface cleared on this batch — `#[repr(u8)]` single discriminant byte
/// (Pod-stored as `u8`). This is THE field the F.2b fold needs to fold `share_lots` as a signed
/// position delta (it is NOT recoverable O(1) at fold time). Convention matches
/// `matching::{SIDE_BID, SIDE_ASK}` (asserted at the handler/integration lane):
/// - `Bid` (0): surfaces BUY into excess supply ⇒ the maker goes LONG (`signed_fill = +share_lots`),
/// - `Ask` (1): surfaces SELL into excess demand ⇒ the maker goes SHORT (`signed_fill = −share_lots`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceFillSide {
 /// Surfaces bought (the maker took the LONG side); `signed_fill = +share_lots`.
 Bid = 0,
 /// Surfaces sold (the maker took the SHORT side); `signed_fill = −share_lots`.
 Ask = 1,
}

impl From<SurfaceFillSide> for u8 {
 /// Inverse of [`TryFrom<u8>`].
 fn from(s: SurfaceFillSide) -> u8 {
 s as u8
 }
}

impl TryFrom<u8> for SurfaceFillSide {
 type Error = InvalidSurfaceFillSideByte;
 fn try_from(b: u8) -> core::result::Result<SurfaceFillSide, InvalidSurfaceFillSideByte> {
 match b {
 0 => Ok(SurfaceFillSide::Bid),
 1 => Ok(SurfaceFillSide::Ask),
 other => Err(InvalidSurfaceFillSideByte(other)),
 }
 }
}

/// Returned by [`TryFrom<u8> for SurfaceFillSide`] when the on-disk byte is not a declared discriminant
/// (`0..=1`) — fail-closed (a corrupted/forged side byte is rejected, never silently mis-routed long).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidSurfaceFillSideByte(pub u8);

impl core::fmt::Display for InvalidSurfaceFillSideByte {
 fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
 write!(
 f,
 "invalid SurfaceFillSide discriminant byte: {} (expected 0..=1)",
 self.0
)
 }
}

// ============================================================================
// SurfaceFillReceiptStatus enum (0 = Uninit / 1 = Settled / 2 = Folded)
// ============================================================================

/// Lifecycle status of a surface-fill receipt — `#[repr(u8)]` single discriminant byte (Pod-stored as
/// `u8`). The 3-state latch: settle `init`s it to `Settled`; the fold flips `Settled → Folded`
/// (write-once); the release requires `Folded` (and leaves it). Zeroable default = `Uninit` (0).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceFillReceiptStatus {
 /// All-zero account body: not yet initialized (the zeroable default before `init`).
 Uninit = 0,
 /// `settle_perp_batch_lc` wrote the frozen share (`share_lots` / `fill_side` / `pc1` / `surface_seq`)
 /// at `init`. The fold reads it.
 Settled = 1,
 /// `apply_surface_fill` (0x007F) folded the share into the maker `PerpPositionPda`. Terminal for the
 /// fold (a 2nd fold sees `Folded ≠ Settled` ⇒ rejected). The release requires this state.
 Folded = 2,
}

impl From<SurfaceFillReceiptStatus> for u8 {
 /// Inverse of [`TryFrom<u8>`].
 fn from(s: SurfaceFillReceiptStatus) -> u8 {
 s as u8
 }
}

impl TryFrom<u8> for SurfaceFillReceiptStatus {
 type Error = InvalidSurfaceFillReceiptStatusByte;
 fn try_from(
 b: u8,
) -> core::result::Result<SurfaceFillReceiptStatus, InvalidSurfaceFillReceiptStatusByte> {
 match b {
 0 => Ok(SurfaceFillReceiptStatus::Uninit),
 1 => Ok(SurfaceFillReceiptStatus::Settled),
 2 => Ok(SurfaceFillReceiptStatus::Folded),
 other => Err(InvalidSurfaceFillReceiptStatusByte(other)),
 }
 }
}

/// Returned by [`TryFrom<u8> for SurfaceFillReceiptStatus`] when the on-disk byte is not a declared
/// discriminant (`0..=2`) — fail-closed (a corrupted/forged status byte is rejected, never silently
/// treated as a valid state).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidSurfaceFillReceiptStatusByte(pub u8);

impl core::fmt::Display for InvalidSurfaceFillReceiptStatusByte {
 fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
 write!(
 f,
 "invalid SurfaceFillReceiptStatus discriminant byte: {} (expected 0..=2)",
 self.0
)
 }
}

/// PURE fold-latch admission (shared by `apply_surface_fill` + the Kani `surface_fold_release_soundness`
/// harness, so the proof verifies the SAME gate the handler runs, never a reflexive expression-vs-itself
/// copy). The fold is admitted IFF the receipt is `Settled`; the caller then flips it to `Folded`
/// (write-once — a 2nd fold sees `Folded` here and is rejected ⇒ no double-fold mints unbacked maker OI).
#[inline]
pub fn surface_fold_admits(status: SurfaceFillReceiptStatus) -> bool {
 matches!(status, SurfaceFillReceiptStatus::Settled)
}

/// PURE release-latch admission on the RECEIPT side (shared by `release_surface_reserve` + Kani). The
/// reserve release requires the fold to have happened, i.e. the receipt is `Folded`. The release's OWN
/// once-only idempotency is the SURFACE's `Released` status (checked in the handler against the surface),
/// NOT this receipt (which stays `Folded`) — so a 2nd release sees the surface already `Released` and is
/// rejected even though the receipt admits.
#[inline]
pub fn surface_release_admits(status: SurfaceFillReceiptStatus) -> bool {
 matches!(status, SurfaceFillReceiptStatus::Folded)
}

/// PURE CHOICE-1 fold reserve delta (shared by `apply_surface_fill` + the Kani
/// `surface_fold_release_soundness` harness — the SAME odometer move the handler runs, never a reflexive
/// copy). The maker position reserve goes `reserved_old -> e_after`, sourced from / returned to `free`:
/// - `e_after >= reserved_old` => MINT `mint = e_after - reserved_old` (`free -= mint ; locked += mint`),
/// - `e_after < reserved_old` => RELEASE the surplus (`free += ; locked -=`).
///
/// Returns `(new_free, new_locked)` or `None` (fail-closed: insufficient `free`, or a u128 over/underflow).
/// VALUE-CONSERVING: when `Some`, `new_free + new_locked == free + locked` (Kani T-FOLD-VALUE-CONSERVED).
/// The surface's `reserved_wcl_atoms` is NOT touched here — it is an INDEPENDENT odometer term returned
/// WHOLE by [`surface_reserve_release_delta`] (CHOICE-1; the two terms compose `locked` without ever
/// double-counting an atom).
#[inline]
pub fn choice1_fold_reserve_delta(
 reserved_old: u128,
 e_after: u128,
 free: u128,
 locked: u128,
) -> Option<(u128, u128)> {
 if e_after >= reserved_old {
 let mint = e_after.checked_sub(reserved_old)?;
 Some((free.checked_sub(mint)?, locked.checked_add(mint)?))
 } else {
 let release = reserved_old.checked_sub(e_after)?;
 Some((free.checked_add(release)?, locked.checked_sub(release)?))
 }
}

/// PURE surface reserve-release delta (shared by `release_surface_reserve` + Kani). Returns the surface's
/// `reserved_wcl` WHOLE to the maker: `free += reserved_wcl ; locked -= reserved_wcl`. Returns
/// `(new_free, new_locked)` or `None` (fail-closed: `locked < reserved_wcl` underflow, or a `free`
/// overflow). VALUE-CONSERVING (Kani T-RELEASE-VALUE-CONSERVED). This returns ONLY the surface term — the
/// position reserve minted by the fold is UNTOUCHED (CHOICE-1).
#[inline]
pub fn surface_reserve_release_delta(
 reserved_wcl: u128,
 free: u128,
 locked: u128,
) -> Option<(u128, u128)> {
 Some((
 free.checked_add(reserved_wcl)?,
 locked.checked_sub(reserved_wcl)?,
))
}

/// Anchor discriminator byte count (sha256("account:SurfaceFillReceiptPda")[..8]).
pub const SURFACE_FILL_RECEIPT_DISCRIMINATOR_LEN: usize = 8;

/// Total rent-relevant account size = 8 (Anchor discriminator) + 95 (Pod body). Python-verified
/// (`spec/byte_equality_surface_fill_receipt.py`); pinned by the offset tests below.
pub const SURFACE_FILL_RECEIPT_PDA_SPACE: usize = SURFACE_FILL_RECEIPT_DISCRIMINATOR_LEN + 95;

#[account(zero_copy(unsafe))]
#[repr(C, packed)]
pub struct SurfaceFillReceiptPda {
 /// @0 The perp market (== the surface's / batch's `market_id`; the first PDA seed; the fold's
 /// attribution scope). align 1.
 pub market_id: [u8; 32],

 /// @32 The maker surface this receipt records (== the `ParametricLiquiditySurfacePda` key; the third
 /// PDA seed). `Pubkey` (align 1 under the const assert; `read_unaligned` in handlers for safety).
 pub surface: Pubkey,

 /// @64 Batch identity slot (`[b"surface_fill_receipt", market_id, batch_slot_le, surface]`; the
 /// second PDA seed). `u64` LE; `read_unaligned` in handlers.
 pub batch_slot: u64,

 /// @72 The surface's `surface_seq` at settle (share provenance). The fold REQUIRES the live
 /// surface's `surface_seq == this` (a re-post between settle and fold ⇒ stale receipt ⇒ rejected).
 /// `u64` LE; `read_unaligned`.
 pub surface_seq: u64,

 /// @80 The per-(surface,batch) cleared share in base lots (MAGNITUDE; mirrors the amount added to
 /// `ParametricLiquiditySurfacePda.filled_epoch_lots` at settle). The fold's signed delta is
 /// `signed_fill = (fill_side == Ask ? −1 : +1) · share_lots`. `u64` LE; `read_unaligned`.
 pub share_lots: u64,

 /// @88 The uniform clearing tick (== `BatchResultPda.pc_tick`; UNSIGNED histogram bucket index). The
 /// fold's price is `fill_price = bound_lo_tick + pc1 · tick_size` in the BOUND epoch frame. `u32` LE;
 /// `read_unaligned`.
 pub pc1: u32,

 /// @92 [`SurfaceFillSide`] discriminant byte (0 = Bid/maker-long, 1 = Ask/maker-short) — THE fold
 /// direction (see the module doc). Pod `u8`; typed via `SurfaceFillSide::try_from` (fail-closed).
 pub fill_side: u8,

 /// @93 [`SurfaceFillReceiptStatus`] discriminant byte (0 = Uninit, 1 = Settled, 2 = Folded). Pod
 /// `u8`; typed via `SurfaceFillReceiptStatus::try_from` (fail-closed on an invalid byte).
 pub status: u8,

 /// @94 Cached PDA bump (`[b"surface_fill_receipt", market_id, batch_slot_le, surface]`).
 /// Defense-in-depth cross-pin alongside Anchor's `seeds + bump`.
 pub bump: u8,
}

#[cfg(test)]
mod layout_tests {
 use super::*;
 use core::mem::{align_of, offset_of, size_of};

 /// The Pod byte layout is LOCKED to the Python-verified field-width table
 /// (`spec/byte_equality_surface_fill_receipt.py`). Any field reorder / width change / padding shift
 /// breaks this test AND the cross-language byte-equality spec — drift is structurally impossible.
 #[test]
 fn surface_fill_receipt_pda_layout_locked() {
 // packed C layout: align 1, size = exact field-width sum (no tail padding).
 assert_eq!(
 align_of::<SurfaceFillReceiptPda>(),
 1,
 "repr(C,packed) ⇒ align 1"
);
 assert_eq!(
 size_of::<SurfaceFillReceiptPda>(),
 95,
 "body = 95 bytes (32+32+8+8+8+4+1+1+1; Python byte-sum confirmed)"
);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, market_id), 0);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, surface), 32);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, batch_slot), 64);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, surface_seq), 72);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, share_lots), 80);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, pc1), 88);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, fill_side), 92);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, status), 93);
 assert_eq!(offset_of!(SurfaceFillReceiptPda, bump), 94);
 assert_eq!(SURFACE_FILL_RECEIPT_PDA_SPACE, 103, "8 disc + 95 body");
 }

 /// Bind the hardcoded `SURFACE_FILL_RECEIPT_DISCRIMINATOR_LEN = 8` (which `SPACE = 103` derives from)
 /// to the ACTUAL Anchor-generated discriminator length — mirrors the Pod-train sibling pins. A future
 /// Anchor upgrade that changed the discriminator width fails HERE, not silently at rent.
 #[test]
 fn surface_fill_receipt_pda_anchor_discriminator_is_eight_bytes() {
 assert_eq!(SurfaceFillReceiptPda::DISCRIMINATOR.len(), 8);
 assert_eq!(
 SURFACE_FILL_RECEIPT_DISCRIMINATOR_LEN,
 SurfaceFillReceiptPda::DISCRIMINATOR.len()
);
 assert_eq!(
 SURFACE_FILL_RECEIPT_PDA_SPACE,
 SurfaceFillReceiptPda::DISCRIMINATOR.len() + 95
);
 }

 #[test]
 fn surface_fill_side_byte_roundtrip_and_fail_closed() {
 for (b, s) in [(0u8, SurfaceFillSide::Bid), (1u8, SurfaceFillSide::Ask)] {
 assert_eq!(u8::from(s), b);
 assert_eq!(SurfaceFillSide::try_from(b), Ok(s));
 }
 // every non-discriminant byte is fail-closed (2..=255).
 for bad in 2u8..=255 {
 assert_eq!(
 SurfaceFillSide::try_from(bad),
 Err(InvalidSurfaceFillSideByte(bad))
);
 }
 }

 #[test]
 fn surface_fill_receipt_status_byte_roundtrip_and_fail_closed() {
 for (b, s) in [
 (0u8, SurfaceFillReceiptStatus::Uninit),
 (1u8, SurfaceFillReceiptStatus::Settled),
 (2u8, SurfaceFillReceiptStatus::Folded),
 ] {
 assert_eq!(u8::from(s), b);
 assert_eq!(SurfaceFillReceiptStatus::try_from(b), Ok(s));
 }
 // every non-discriminant byte is fail-closed (3..=255).
 for bad in 3u8..=255 {
 assert_eq!(
 SurfaceFillReceiptStatus::try_from(bad),
 Err(InvalidSurfaceFillReceiptStatusByte(bad))
);
 }
 }

 /// The pure latch helpers admit exactly their one state (the Kani / handler shared gate).
 #[test]
 fn surface_latch_helpers_admit_exact_state() {
 assert!(surface_fold_admits(SurfaceFillReceiptStatus::Settled));
 assert!(!surface_fold_admits(SurfaceFillReceiptStatus::Uninit));
 assert!(!surface_fold_admits(SurfaceFillReceiptStatus::Folded));
 assert!(surface_release_admits(SurfaceFillReceiptStatus::Folded));
 assert!(!surface_release_admits(SurfaceFillReceiptStatus::Uninit));
 assert!(!surface_release_admits(SurfaceFillReceiptStatus::Settled));
 }

 fn sample() -> SurfaceFillReceiptPda {
 SurfaceFillReceiptPda {
 market_id: [0x42; 32],
 surface: Pubkey::new_from_array([0x41; 32]),
 batch_slot: 7,
 surface_seq: 9,
 share_lots: 1_000,
 pc1: 123,
 fill_side: u8::from(SurfaceFillSide::Ask),
 status: u8::from(SurfaceFillReceiptStatus::Settled),
 bump: 254,
 }
 }

 /// Pod round-trip: `bytemuck::bytes_of` + `from_bytes` byte-exact preserve every field. The align > 1
 /// fields (`surface` Pubkey, the three `u64`, the `u32`) are read via `core::ptr::read_unaligned`.
 #[test]
 fn surface_fill_receipt_pda_pod_round_trip() {
 let s = sample();
 let bytes: &[u8] = anchor_lang::__private::bytemuck::bytes_of(&s);
 assert_eq!(bytes.len(), 95);
 let back: &SurfaceFillReceiptPda = anchor_lang::__private::bytemuck::from_bytes(bytes);
 // align=1 fields (plain reference OK).
 assert_eq!(back.market_id, s.market_id);
 assert_eq!(back.fill_side, s.fill_side);
 assert_eq!(back.status, s.status);
 assert_eq!(back.bump, s.bump);
 // align>1 fields via read_unaligned.
 let surface: Pubkey =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.surface)) };
 assert_eq!(surface, s.surface);
 let slot: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.batch_slot)) };
 assert_eq!(slot, 7);
 let seq: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.surface_seq)) };
 assert_eq!(seq, 9);
 let share: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.share_lots)) };
 assert_eq!(share, 1_000);
 let pc1: u32 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(back.pc1)) };
 assert_eq!(pc1, 123);
 }

 /// `bytemuck::Zeroable::zeroed()` lands on the pre-init default: `status = 0 = Uninit`,
 /// `fill_side = 0 = Bid`, all bytes zero — the valid `init_if_needed`-fresh state the settle `init`
 /// transitions to `Settled`.
 #[test]
 fn surface_fill_receipt_pda_zeroable_defaults() {
 let s: SurfaceFillReceiptPda = anchor_lang::__private::bytemuck::Zeroable::zeroed();
 assert_eq!(s.status, u8::from(SurfaceFillReceiptStatus::Uninit));
 assert_eq!(
 SurfaceFillReceiptStatus::try_from(s.status),
 Ok(SurfaceFillReceiptStatus::Uninit)
);
 assert_eq!(s.fill_side, u8::from(SurfaceFillSide::Bid));
 assert_eq!(s.market_id, [0u8; 32]);
 assert_eq!(s.surface, Pubkey::default());
 let bytes: &[u8] = anchor_lang::__private::bytemuck::bytes_of(&s);
 assert_eq!(bytes.len(), 95);
 assert!(bytes.iter().all(|&b| b == 0));
 }

 /// Little-endian wire pin for `batch_slot` (u64 @64), `surface_seq` (u64 @72), `share_lots` (u64 @80),
 /// `pc1` (u32 @88) — the multi-byte fields must encode the SAME bytes the Python
 /// `struct.pack('<Q'/'<I')` lane writes.
 #[test]
 fn surface_fill_receipt_pda_multibyte_fields_are_little_endian() {
 let mut s: SurfaceFillReceiptPda = anchor_lang::__private::bytemuck::Zeroable::zeroed();
 s.batch_slot = 0x0123_4567_89AB_CDEF;
 s.surface_seq = 0x0011_2233_4455_6677;
 s.share_lots = 0x8899_AABB_CCDD_EEFF;
 s.pc1 = 0x0A0B_0C0D;
 let bytes: &[u8] = anchor_lang::__private::bytemuck::bytes_of(&s);
 assert_eq!(
 &bytes[64..72],
 &[0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01]
);
 assert_eq!(
 &bytes[72..80],
 &[0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x00]
);
 assert_eq!(
 &bytes[80..88],
 &[0xFF, 0xEE, 0xDD, 0xCC, 0xBB, 0xAA, 0x99, 0x88]
);
 assert_eq!(&bytes[88..92], &[0x0D, 0x0C, 0x0B, 0x0A]);
 // the three trailing single bytes sit at 92/93/94.
 assert_eq!(bytes.len(), 95);
 }

 /// Rust↔Python byte-for-byte lock: `bytemuck::bytes_of(sample)` MUST equal the golden hex the BLIND
 /// Python oracle (`spec/byte_equality_surface_fill_receipt.py`) independently produced for the SAME
 /// sample — the cross-language schema lock for this PDA (the TypeScript decoder is verified against
 /// the same golden separately).
 #[test]
 fn surface_fill_receipt_pda_golden_matches_python_oracle() {
 let s = sample();
 let bytes: &[u8] = anchor_lang::__private::bytemuck::bytes_of(&s);
 let hex: String = bytes.iter().map(|b| format!("{:02x}", b)).collect();
 // The blind Python oracle's golden for {0x42*32, 0x41*32, 7, 9, 1000, 123, Ask, Settled, 254}.
 let expected = format!(
 "{}{}{}{}{}{}{}{}{}",
 "42".repeat(32), // market_id
 "41".repeat(32), // surface
 "0700000000000000", // batch_slot = 7 (u64 LE)
 "0900000000000000", // surface_seq = 9
 "e803000000000000", // share_lots = 1000
 "7b000000", // pc1 = 123 (u32 LE)
 "01", // fill_side = Ask
 "01", // status = Settled
 "fe", // bump = 254
);
 assert_eq!(
 hex, expected,
 "Rust bytes must equal the Python oracle golden"
);
 assert_eq!(hex.len(), 95 * 2, "95-byte body = 190 hex chars");
 }
}

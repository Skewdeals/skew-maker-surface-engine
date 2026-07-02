//! `release_surface_reserve` (disc `0x0080`) — the maker-surface reserve RELEASE.
//!
//! (Universal Risk Netting + Liquidity Compression Rail;
//!). Authority: `docs/ops/` §14.6 (D2 = CHOICE-1) /
//! §14.9 + `docs/ops/` §3.
//!
//! ## What it does
//!
//! After the sibling `apply_surface_fill` (0x007F) folds a surface's cleared share into the maker position
//! (the [`SurfaceFillReceiptPda`] latched `Folded`), this handler returns the surface's
//! `reserved_wcl_atoms` WHOLE to the maker and retires the surface:
//! - require the receipt is `Folded` (the fold happened — fold-then-release keeps the maker maximally
//! reserved throughout),
//! - require the surface is NOT already `Released` (the release's own once-only idempotency latch),
//! - `locked −= reserved_wcl ; free += reserved_wcl` (`checked_sub` on `locked` — the
//! `release_capstranded` discipline; reads the LIVE on-disk `surface.reserved_wcl_atoms`),
//! - set the surface `status := Released` (TERMINAL) ATOMICALLY; `update_parametric_surface` refuses to
//! re-activate a `Released` surface (else unbacked maker depth next batch).
//!
//! CHOICE-1: the surface's `reserved_wcl_atoms` and the position's `reserved_collateral` (minted by the
//! fold from `free`) are INDEPENDENT odometer terms — this release returns ONLY `reserved_wcl_atoms`,
//! never the position reserve. CHOICE-2's "release-FULL" double-frees ⇒ insolvent (Z3-proven, canary
//! `choice2-double-count`). The release is value-conserving (`free + locked` unchanged; Z3
//! `T-VALUE-CONSERVED`) and preserves the surviving odometer `locked == Σ pos.reserved + …` (Z3
//! `T-FOLD-RELEASE-NO-DOUBLE-COUNT`). Permissionless cranker; owner-seed-bound. NO token CPI.

use crate::pda::{
 SEED_LABEL_PARAMETRIC_SURFACE, SEED_LABEL_SURFACE_FILL_RECEIPT, SEED_LABEL_UNIFIED_RISK_ACCOUNT,
};
use crate::state::parametric_liquidity_surface::{
 ParametricLiquiditySurfacePda, ParametricSurfaceStatus,
};
use crate::state::surface_fill_receipt::{
 surface_release_admits, surface_reserve_release_delta, SurfaceFillReceiptPda,
 SurfaceFillReceiptStatus,
};
use crate::state::unified_risk_account::UnifiedRiskAccountPda;
use anchor_lang::prelude::*;

/// Call descriptor for `release_surface_reserve`. Borsh wire = 32 + 8 + 32 + 32 + 2 = **106 bytes**.
#[derive(AnchorSerialize, AnchorDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct ReleaseSurfaceReserveDescriptor {
 /// The perp market (the surface / receipt PDA seed).
 pub market_id: [u8; 32],
 /// The market_id-keyed batch whose `SurfaceFillReceiptPda` was `Folded` by `apply_surface_fill`.
 pub batch_slot: u64,
 /// The maker (surface owner; the `UnifiedRiskAccountPda` seed). Cross-checked `== maker_risk_account.owner`.
 pub maker_owner: Pubkey,
 /// The market settlement mint (the `UnifiedRiskAccountPda` seed).
 pub settlement_mint: Pubkey,
 /// The surface policy id (the `ParametricLiquiditySurfacePda` seed-3).
 pub surface_policy_id: u16,
}

/// Anchor account context for `release_surface_reserve`.
#[derive(Accounts)]
#[instruction(descriptor: ReleaseSurfaceReserveDescriptor)]
pub struct ReleaseSurfaceReserve<'info> {
 /// PERMISSIONLESS cranker (any `Signer`; no on-chain authority — the reserve returns to the maker's
 /// own account regardless of who cranks).
 pub cranker: Signer<'info>,

 /// The maker's `UnifiedRiskAccountPda` (mut — `locked → free` by `reserved_wcl_atoms`).
 #[account(
 mut,
 seeds = [
 SEED_LABEL_UNIFIED_RISK_ACCOUNT,
 descriptor.maker_owner.as_ref(),
 descriptor.settlement_mint.as_ref(),
 ],
 bump,
)]
 pub maker_risk_account: AccountLoader<'info, UnifiedRiskAccountPda>,

 /// The maker surface (mut — `status → Released`; supplies the LIVE `reserved_wcl_atoms`). Seed-bound
 /// to (market_id, maker_risk_account, surface_policy_id).
 #[account(
 mut,
 seeds = [
 SEED_LABEL_PARAMETRIC_SURFACE,
 descriptor.market_id.as_ref(),
 maker_risk_account.key().as_ref(),
 &descriptor.surface_policy_id.to_le_bytes(),
 ],
 bump,
)]
 pub surface: AccountLoader<'info, ParametricLiquiditySurfacePda>,

 /// The per-(market, batch_slot, surface) RECEIPT-AT-SETTLE record (read-only; require `Folded` — the
 /// ordering gate). Seed-bound to the surface key.
 #[account(
 seeds = [
 SEED_LABEL_SURFACE_FILL_RECEIPT,
 descriptor.market_id.as_ref(),
 &descriptor.batch_slot.to_le_bytes(),
 surface.key().as_ref(),
 ],
 bump,
)]
 pub surface_fill_receipt: AccountLoader<'info, SurfaceFillReceiptPda>,
}

/// Typed error variants for `release_surface_reserve`.
#[error_code]
pub enum ReleaseSurfaceReserveError {
 /// The `SurfaceFillReceiptPda` is not `Folded` (the fold has not happened, or invalid byte) —
 /// fail-closed (the fold-then-release ordering gate).
 #[msg("Surface fill receipt is not Folded (fold the surface fill first)")]
 ReceiptNotFolded,
 /// The receipt's identity (`market_id` / `batch_slot` / `surface`) disagrees — fail-closed.
 #[msg("Surface fill receipt binding (market_id / batch_slot / surface) mismatch")]
 ReceiptBindingMismatch,
 /// The surface is already `Released` — fail-closed (the once-only release idempotency latch; a 2nd
 /// release would return `reserved_wcl` twice).
 #[msg("Surface reserve already released (Released is terminal)")]
 SurfaceAlreadyReleased,
 /// The surface's on-disk status byte is not a declared discriminant (corrupt/forged) — fail-closed.
 #[msg("Invalid surface status byte")]
 InvalidSurfaceStatus,
 /// The surface's identity (`maker_risk_account` / `market_id`) disagrees — fail-closed.
 #[msg("Surface binding (maker_risk_account / market_id) mismatch")]
 SurfaceBindingMismatch,
 /// The maker `UnifiedRiskAccountPda` owner mismatch — fail-closed.
 #[msg("Maker risk account owner mismatch")]
 MakerAccountInvalid,
 /// `locked_epoch_collateral < reserved_wcl_atoms` (the `checked_sub` underflowed) — an odometer
 /// inconsistency; fail-closed.
 #[msg("locked < reserved_wcl_atoms on release (odometer underflow / overflow)")]
 ReleaseUnderflow,
}

/// Anchor `#[program]`-callable entry point.
pub fn handler(
 ctx: Context<ReleaseSurfaceReserve>,
 descriptor: ReleaseSurfaceReserveDescriptor,
) -> Result<()> {
 // ---- G1: receipt Folded + identity (the fold happened) --------------------------------------
 {
 let r = ctx.accounts.surface_fill_receipt.load()?;
 let status = SurfaceFillReceiptStatus::try_from(r.status)
 .map_err(|_| error!(ReleaseSurfaceReserveError::ReceiptNotFolded))?;
 require!(
 surface_release_admits(status),
 ReleaseSurfaceReserveError::ReceiptNotFolded
);
 require!(
 r.market_id == descriptor.market_id,
 ReleaseSurfaceReserveError::ReceiptBindingMismatch
);
 let bslot: u64 = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(r.batch_slot)) };
 require!(
 bslot == descriptor.batch_slot,
 ReleaseSurfaceReserveError::ReceiptBindingMismatch
);
 require_keys_eq!(
 r.surface,
 ctx.accounts.surface.key(),
 ReleaseSurfaceReserveError::ReceiptBindingMismatch
);
 }

 // ---- G2: surface NOT already Released; read reserved_wcl; set Released ATOMICALLY ------------
 let reserved_wcl: u128 = {
 let mut s = ctx.accounts.surface.load_mut()?;
 require_keys_eq!(
 s.maker_risk_account,
 ctx.accounts.maker_risk_account.key(),
 ReleaseSurfaceReserveError::SurfaceBindingMismatch
);
 require!(
 s.market_id == descriptor.market_id,
 ReleaseSurfaceReserveError::SurfaceBindingMismatch
);
 let status = ParametricSurfaceStatus::try_from(s.status)
 .map_err(|_| error!(ReleaseSurfaceReserveError::InvalidSurfaceStatus))?;
 // the once-only idempotency latch — a 2nd release sees Released and is rejected.
 require!(
 status != ParametricSurfaceStatus::Released,
 ReleaseSurfaceReserveError::SurfaceAlreadyReleased
);
 let wcl: crate::types::Atoms =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(s.reserved_wcl_atoms)) };
 // retire the surface TERMINAL (status is excluded from surface_hash, so this does NOT invalidate
 // the content-address). `update_parametric_surface` refuses to re-activate a Released surface.
 s.status = u8::from(ParametricSurfaceStatus::Released);
 wcl.0
 };

 // ---- G3: return reserved_wcl WHOLE to the maker (locked -> free; checked) --------------------
 {
 let mut a = ctx.accounts.maker_risk_account.load_mut()?;
 require!(
 a.owner == descriptor.maker_owner,
 ReleaseSurfaceReserveError::MakerAccountInvalid
);
 let free: crate::types::Atoms =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(a.free_collateral)) };
 let locked: crate::types::Atoms =
 unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(a.locked_epoch_collateral)) };
 // ODO: the surface's reserved_wcl leaves `locked` (the surface term) and returns to `free`. The
 // position reserve (minted by the fold) is UNTOUCHED — independent terms (no double-free).
 // the SHARED pure kernel (Kani `surface_fold_release_soundness` proves it value-conserving). None
 // => locked < reserved_wcl underflow (the realistic case) / free overflow (unreachable). Fail-closed.
 let (new_free, new_locked) = surface_reserve_release_delta(reserved_wcl, free.0, locked.0)
 .ok_or(error!(ReleaseSurfaceReserveError::ReleaseUnderflow))?;
 unsafe {
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(a.free_collateral),
 crate::types::Atoms(new_free),
);
 core::ptr::write_unaligned(
 core::ptr::addr_of_mut!(a.locked_epoch_collateral),
 crate::types::Atoms(new_locked),
);
 }
 }

 Ok(())
}

#[cfg(test)]
mod tests {
 #[test]
 fn release_surface_reserve_disc_is_0x0080() {
 assert_eq!(crate::dispatcher_band::DISC_RELEASE_SURFACE_RESERVE, 0x0080);
 }
}

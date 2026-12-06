-- SPDX-License-Identifier: MIT
-- Turso / SQLite-compatible embedded ledger for proof-carrying SRAM allocation receipts.

CREATE TABLE IF NOT EXISTS edge_allocation_receipts (
  receipt_id TEXT PRIMARY KEY,
  target_arch TEXT NOT NULL CHECK (target_arch IN ('coral-edgetpu', 'amd-xdna2', 'cloud-tpu')),
  naive_bytes INTEGER NOT NULL CHECK (naive_bytes > 0),
  planned_bytes INTEGER NOT NULL CHECK (planned_bytes > 0),
  reduction_pct REAL NOT NULL,
  proof_sha256 TEXT NOT NULL CHECK (length(proof_sha256) = 64),
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_edge_receipts_target
  ON edge_allocation_receipts (target_arch, created_at DESC);

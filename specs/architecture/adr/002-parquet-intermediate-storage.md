# ADR 002: Parquet for Intermediate Storage

## Status
Accepted

## Context
Passing intermediate datasets (validated data, splits, residuals) between pipeline stages requires a robust serialization format. CSV loses exact data types (e.g., categoricals, specific datetime precision) and is slower to read/write.

## Decision
All intermediate dataset serialization between CLI stages MUST use Apache Parquet with Snappy compression.

## Consequences
*   Preserves exact dtypes and null representations.
*   Reduces disk IO overhead and storage footprint.

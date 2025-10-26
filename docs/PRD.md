# Product Requirements (PRD)

## Problem
Clinical-trial analysis and tooling need realistic data, but PHI is restricted and slow to access.

## Solution
A synthetic data generator + validator + light review UI that produces realistic EDC/SDTM tables and TMF docs for planning, testing, and demos.

## Users
- Biostatisticians, clinical data managers, data scientists

## Key Features
- Constraint-aware generation (LLM or rules)
- Quick validation (means, sd, ranges, AE counts, fever logic)
- Simple UI to inspect, repair, and download
- Open-source with MIT license

## Success Metrics
- Time to usable dataset (< 5 minutes)
- All validation checks pass on first iteration
- Easy to replicate: fresh install runs in < 2 minutes

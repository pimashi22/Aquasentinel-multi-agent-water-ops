# Authoritative water-quality source index

Last reviewed: 2026-09-13

This is retrieval context, not a substitute for legislation, laboratory testing, or
professional public-health judgment. The software must not infer that water is safe
from consumption or flow measurements.

## World Health Organization

**Guidelines for drinking-water quality: fourth edition incorporating the first,
second and third addenda** (17 June 2026), ISBN 978-92-4-012122-5.

Official source: https://www.who.int/publications/i/item/9789240121225

The WHO describes a catchment-to-consumer, risk-based framework involving health-based
targets, water safety plans, sanitary inspection, and independent surveillance. In this
system, any contamination complaint is therefore a high-priority, human-reviewable
incident; it is never auto-closed from model output.

## Sri Lanka Standards Institution

**SLS 614:2013 — Potable water (first revision).**

Official catalogue: https://slsi.lk/web/wp-content/uploads/2023/01/SLS-Catalogue-2021.pdf

The SLSI catalogue describes SLS 614:2013 as specifying requirements, sampling, and
test methods for determining whether water is suitable for drinking, culinary, and
food-industry use across public and private supplies. The standard's full licensed text
is not bundled here. A real deployment must obtain it from SLSI, confirm whether it has
been revised, and encode thresholds only after review by the utility's water-quality
specialists.

## Safe use inside this project

- Consumption anomalies can suggest a leak, interruption, or sensor fault; they cannot
  diagnose contamination.
- Water-quality complaints require prompt operator review and appropriate sampling.
- Retrieved guidance should be shown with its source and review date.
- National law and standards take precedence over generic international guidance.

"""Statistics miners: read symbolic datasets and keep only counts, never notes or files.

The output is small JSON of patterns and frequencies (drum bars, chord progressions, bass rhythms,
melodic intervals). Generators can sample from it; nothing here copies a composition. Datasets stay
under ~/.cache/mat/data and never enter the repo (CLAUDE.md, ADR-0004).
"""

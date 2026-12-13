# CVTL literature

This branch tracks this guide and [bibliography.csv](bibliography.csv). The 15 full-text
PDFs in the owner's local CVTL library remain on disk and are Git-ignored. File links
in the inventory open that local collection only; a fresh checkout contains the
bibliography and DOI links, not the PDFs, provenance sidecars or maintenance scripts.
The original PDF bytes have not been edited.

The indexes are:

- `library-manifest.json` (local only) — full record per file: title, DOI(s),
  type, year, venue, volume, citation pages, authors, PDF page count, byte size,
  sha256, and where the copy came from.
- [bibliography.csv](bibliography.csv) — one row per file: title, doi, second_doi, type,
  filename, source, sha256, bytes, pages. `source` is a path relative to the repository
  root for files copied from inside the repository, and the original file name for files
  copied from the owner's `~/Downloads`.

## Reading for C1 and OED2

The [interdisciplinary review](../docs/KVTN_LITERATURE_REVIEW.md#15-как-проектировать-измерение-неизвестной-кривой)
connects transient boiling and quenching, reaction calorimetry, battery testing,
closed-loop identification and goal-oriented experimental design. The
[comparison plan](../docs/KVTN_LITERATURE_REVIEW.md#16-что-меняется-в-программе-c1-и-oed2)
explains how to distinguish processing, control and physical changes in the curve.
Both sections cite publications inline. The CSV inventories only local PDF files.

## Scope

The set answers three questions the project asks of the literature:

1. **How does a two-stage GM or pulse-tube cold head actually behave in time?**
   Transient and steady cooling power, off-state thermodynamics, cooldown, load maps,
   and the system-identification view of the cold head as a thermal network —
   Grossman 2011 (+2012 erratum), Jagga 2021, Lotze 2025, Chao 2024, Sosso 2018,
   Snodgrass 2022 and 2024, Authelet 2026, Wirths 2020, Ghorbani 2026.
2. **What limits the thermal path between the load, the stages and the sensor?**
   Contact and boundary resistance of pressed joints at cryogenic temperatures —
   Gmelin 1999 and the Woodcraft 2001 comment on it — plus the 4 K hysteresis
   behaviour of a GM cold head (Bonney 2003).
3. **What are the material properties behind those paths?**
   Low-temperature specific heat of copper, silver and gold (Martin 1973), the
   reference material for the copper thermal mass.

Not in this folder: the GUM uncertainty guides, the NIST OFHC copper data sheet,
vendor manuals and handbook tables that the review registry also cites. Those were
never supplied as PDFs here and are deliberately not invented or downloaded
(see [Known gaps](#known-gaps)).

## Naming

- File name = **full actual English article title** from the article itself, then `.pdf`.
  No internal ids, no author-year keys, no abbreviations.
- Characters a filesystem or a link cannot carry safely are folded, not dropped:
  `:` and `/` become ` — ` (space, em dash, space). A title whose own punctuation
  includes an em dash keeps it, so the fold is readable as a title/subtitle break.
- A file that bundles a correction is named
  `<full original title> — with 2012 erratum.pdf`; the erratum DOI is recorded as
  `second_doi` and the file keeps both DOIs.
- Supplementary material is named
  `<full parent article title> — Supplementary Information.pdf`. It is never labelled
  or indexed as a separate article: it carries the parent DOI and the type
  `journal-article-supplement`.
- Collision rule, for a future run that finds an existing file with the same title but
  different bytes: identical bytes are reused in place, different bytes get a
  ` (year, sha8)` suffix. Nothing is ever overwritten.

## Preservation and provenance

- Every file was copied and verified against its source before cleanup. The owner
  subsequently authorized removing matching articles from `~/Downloads`.
  `download-cleanup.json` (local only) records exact byte-verified copies
  moved to the user's Trash. Unmatched downloads were left untouched. Repository
  PDFs in the owner's local library are the durable copies; the cleanup does not modify their bytes.
- Twelve files came from the review corpus folder
  `.local/output/vtn-fulltext-note-20261116/papers/`. Eleven of those are byte-identical
  to the owner's `~/Downloads` originals with the same sha256; the twelfth (the
  Snodgrass supplement) was obtained from the publisher's supplement URL and it
  exists only in that corpus folder. Three further files came straight from
  `~/Downloads`. Each file's origin is recorded per item in
  the local `library-manifest.json`.
- Contents are untouched: page geometry, publisher cover pages and any download stamp a
  publisher printed into the PDF stay as the owner received them. The metadata written
  here — this page, the manifest, the CSV — contains no IP address, no download stamp
  and no credential.
- DOI and title for every item were confirmed against the document itself (title on
  page 1, DOI printed in the article where the publisher prints one) and, for the DOI
  record, against OpenAlex/Crossref metadata. Lotze 2025 is the one DOI not yet indexed
  by OpenAlex; its DOI is printed on page 1 of the PDF.

## Inventory

Sorted by publication year. The link text is the file name; the DOI resolves to the
publisher record.

| # | Article (file) | Year | Venue | Type | DOI | Pages |
|---:|---|---:|---|---|---|---:|
| 1 | [Specific Heat of Copper, Silver, and Gold below 30°K](<Specific Heat of Copper, Silver, and Gold below 30°K.pdf>) | 1973 | Physical Review B 8, 5357 | journal article | [10.1103/PhysRevB.8.5357](https://doi.org/10.1103/PhysRevB.8.5357) | 4 |
| 2 | [Thermal boundary resistance of mechanical contacts between solids at sub-ambient temperatures](<Thermal boundary resistance of mechanical contacts between solids at sub-ambient temperatures.pdf>) | 1999 | Journal of Physics D: Applied Physics 32, R19 | journal article | [10.1088/0022-3727/32/6/004](https://doi.org/10.1088/0022-3727/32/6/004) | 26 |
| 3 | [Comment on ‘thermal boundary resistance of mechanical contacts between solids at sub-ambient temperatures’](<Comment on ‘thermal boundary resistance of mechanical contacts between solids at sub-ambient temperatures’.pdf>) | 2001 | Journal of Physics D: Applied Physics 34, 2932 | journal article | [10.1088/0022-3727/34/18/401](https://doi.org/10.1088/0022-3727/34/18/401) | 4 |
| 4 | [Thermal Hysteresis at 4 K with a GM Cryocooler](<Thermal Hysteresis at 4 K with a GM Cryocooler.pdf>) | 2003 | Cryocoolers 12, 411 | book chapter | [10.1007/0-306-47919-2_54](https://doi.org/10.1007/0-306-47919-2_54) | 9 |
| 5 | [Model for transient behavior of pulse tube cryocooler — with 2012 erratum](<Model for transient behavior of pulse tube cryocooler — with 2012 erratum.pdf>) | 2011 | Cryogenics 51, 124 | article + erratum | [10.1016/j.cryogenics.2010.12.007](https://doi.org/10.1016/j.cryogenics.2010.12.007) | 10 |
| 6 | [Experimental analysis of the thermal behavior of a GM cryocooler based on linear system theory](<Experimental analysis of the thermal behavior of a GM cryocooler based on linear system theory.pdf>) | 2018 | International Journal of Refrigeration 92, 125 | journal article | [10.1016/j.ijrefrig.2018.04.016](https://doi.org/10.1016/j.ijrefrig.2018.04.016) | 8 |
| 7 | [Load map of sumitomo 415DP cryocooler in the temperature range of 40-400K](<Load map of sumitomo 415DP cryocooler in the temperature range of 40-400K.pdf>) | 2020 | IOP Conf. Ser.: Mater. Sci. Eng. 755, 012042 | conference paper | [10.1088/1757-899X/755/1/012042](https://doi.org/10.1088/1757-899X/755/1/012042) | 9 |
| 8 | [Systematic approach to determine the transient cooling power and heat leak of a commercial pulse tube cryocooler](<Systematic approach to determine the transient cooling power and heat leak of a commercial pulse tube cryocooler.pdf>) | 2021 | Cryogenics 113, 103228 | journal article | [10.1016/j.cryogenics.2020.103228](https://doi.org/10.1016/j.cryogenics.2020.103228) | 7 |
| 9 | [Optimal absorption of distributed and conductive heat loads with cryocooler regenerators](<Optimal absorption of distributed and conductive heat loads with cryocooler regenerators.pdf>) | 2022 | IOP Conf. Ser.: Mater. Sci. Eng. 1240, 012131 | conference paper | [10.1088/1757-899X/1240/1/012131](https://doi.org/10.1088/1757-899X/1240/1/012131) | 13 |
| 10 | [Dynamic acoustic optimization of pulse tube refrigerators for rapid cooldown](<Dynamic acoustic optimization of pulse tube refrigerators for rapid cooldown.pdf>) | 2024 | Nature Communications 15, 3386 | journal article | [10.1038/s41467-024-47561-5](https://doi.org/10.1038/s41467-024-47561-5) | 8 |
| 11 | [Dynamic acoustic optimization of pulse tube refrigerators for rapid cooldown — Supplementary Information](<Dynamic acoustic optimization of pulse tube refrigerators for rapid cooldown — Supplementary Information.pdf>) | 2024 | Nature Communications 15, 3386 | supplementary information | [10.1038/s41467-024-47561-5](https://doi.org/10.1038/s41467-024-47561-5) | 21 |
| 12 | [A high capacity GM cryocooler working at liquid helium temperatures for horizontal operation](<A high capacity GM cryocooler working at liquid helium temperatures for horizontal operation.pdf>) | 2024 | Applied Thermal Engineering 244, 122765 | journal article | [10.1016/j.applthermaleng.2024.122765](https://doi.org/10.1016/j.applthermaleng.2024.122765) | 6 |
| 13 | [An experimental method for modelling the off-state thermodynamics of a cryocooler](<An experimental method for modelling the off-state thermodynamics of a cryocooler.pdf>) | 2025 | Cryogenics 152, 104203 | journal article | [10.1016/j.cryogenics.2025.104203](https://doi.org/10.1016/j.cryogenics.2025.104203) | 8 |
| 14 | [Parametric thermal characterization of Sumitomo RDE-418D4 two-stage Gifford-McMahon cryocooler](<Parametric thermal characterization of Sumitomo RDE-418D4 two-stage Gifford-McMahon cryocooler.pdf>) | 2026 | IOP Conf. Ser.: Mater. Sci. Eng. 1344, 012105 | conference paper | [10.1088/1757-899X/1344/1/012105](https://doi.org/10.1088/1757-899X/1344/1/012105) | 8 |
| 15 | [Thermal hardware-in-the-loop — concept, implementation, and experimental validation](<Thermal hardware-in-the-loop — concept, implementation, and experimental validation.pdf>) | 2026 | Energy Conversion and Management: X 31, 101940 | journal article | [10.1016/j.ecmx.2026.101940](https://doi.org/10.1016/j.ecmx.2026.101940) | 17 |

### Combined files and derivatives

- **#5 Grossman 2011** is one 10-page file that holds three things in publisher order:
  the 8-page article (Cryogenics 51 (2011) 124–131, `10.1016/j.cryogenics.2010.12.007`),
  the "Update" notice page, and the erratum (Cryogenics 52 (2012) 442,
  [10.1016/j.cryogenics.2012.04.005](https://doi.org/10.1016/j.cryogenics.2012.04.005)).
  The erratum corrects Eq. (1): the right-hand side should read `U(T0 − Tm) − Q` instead
  of `Q − U(T0 − Tm)`. Cite the original DOI for the model; cite the erratum DOI for the
  corrected equation. The file is kept whole rather than split, and its name says so.
- **#11 Snodgrass 2024 supplement** is the 21-page Supplementary Information for #10, not
  a separate publication. Its DOI is the parent article's; do not cite it as an article
  of its own.

## Verification

Run the following only in the owner's existing library with the local PDFs, provenance
sidecars, verifier and original sources or cleanup receipts. A clean checkout supplies
the PDF filenames, sizes and SHA-256 values through `bibliography.csv`.

```sh
python3 literature/tools/verify_library.py
```

The checker re-reads the PDFs on disk and both index files rather than trusting the
import, and exits 0 only if all of the following hold: every indexed file exists with its
recorded sha256, byte size and page count; every copy hashes to the present source or
the source hash recorded before authorized cleanup; every file name is the full title (plus the erratum/supplement
label) with no raw `:` or `/`; the title is present on page 1 of the file that carries
its name; no two distinct files share a sha256; [bibliography.csv](bibliography.csv)
  agrees row-for-row with the local `library-manifest.json`; every relative
link on this page resolves, every PDF here is linked, no link leaves this folder, and no
link text is shorter than the full title; and none of the metadata files contains an IP
address.

To rebuild or extend the folder, edit the entry list in
the local `tools/import_pdfs.py` and run it from the repository root; it
copies, verifies and rewrites the two index files, and re-running it is safe. Then run
the checker again.

## Known gaps

References that the review registry cites but for which no user-supplied PDF is in this
corpus, and which were deliberately not fetched: "Determination of the temperature vs
power dynamic behavior of a cryocooler via two independent methods in time and frequency
domain" (Meas. 2018, `10.1016/j.mex.2018.06.013`); Yovanovich's pressed-contact
conductance chapter (1993); the 1997 Jahresbericht thermal-contact data; the NIST OFHC
copper data sheet; GUM (`JCGM 100:2008`) and its Monte Carlo supplement
(`JCGM 101:2008`); "Calorimetry under non-ideal conditions using system identification"
(2019, `10.1007/s10973-019-08271-z`); "Active suppression of temperature oscillation
from a pulse-tube cryocooler in a cryogen-free cryostat: Part 2" (2020,
`10.1016/j.cryogenics.2020.103096`); and "Input Spectrum Design for Identification of a
Thermostat System" (2023, `10.1109/ACCESS.2023.3234255`). Adding any of them means
obtaining a copy, confirming title and DOI on its first page, and adding an entry to
the local `tools/import_pdfs.py`.

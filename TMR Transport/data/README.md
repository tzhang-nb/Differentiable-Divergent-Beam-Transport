# Required local response-table files

The transport scripts expect the lab-supplied response-table pair:

- `TPRTable10x10_bg0.header`
- `TPRTable10x10_bg0.img`

These source files are excluded from the public Git repository until permission to redistribute them is confirmed. Place the authorized files in this directory before running the TMR transport experiments. The implementation currently reads 300 little-endian float32 values and interprets the table at 2 mm spacing; see `../Methods.md` and `results/lab_6x/input_metadata.json` for hashes and unresolved interpretation details.

Do not treat the data description above as confirmation that the original table is calibrated, clinically applicable, or licensed for redistribution.

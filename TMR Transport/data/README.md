# Included response-table files

The transport scripts use the response-table pair included in this repository:

- `TPRTable10x10_bg0.header`
- `TPRTable10x10_bg0.img`

The implementation reads 300 little-endian float32 values and interprets the table at 2 mm spacing. The raw files are preserved without rescaling or peak normalization. See [`../Methods.md`](../Methods.md) and [`../results/lab_6x/input_metadata.json`](../results/lab_6x/input_metadata.json) for the decoding convention, hashes, and unresolved interpretation details.

The table is identified by the project as 6X TMR data; the header does not establish beam quality, measurement conditions, normalization reference, or absolute dose calibration. Model outputs therefore remain relative surrogate values, not dose in Gy.

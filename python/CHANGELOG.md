# Changelog

Versioned independently of the `cnv-sc-rs` core; `__core_version__` gives the
vendored core.

## 0.1.1

- Built against `cnv-sc-rs` 0.2.0. No Python API change; block read failures
  surface as `CnvError`.

## 0.1.0

First version. `infer_cnv` and `infer_cnv_adata` over `cnv-sc-rs` 0.1.0, with
`CnvParams`, `CnvResult` and `CnvError`.

# Architecture

```text
Input
  -> FAFEncoder
     -> FCVCStackedConvBlocks at each stage, including the bottleneck
     -> Ordered multiscale feature list
  -> FAFDecoder
     -> Transposed convolution of the lower-resolution feature
     -> V-CEG gating of the matching encoder skip
     -> Concatenation along the channel axis
     -> Ordinary convolution and ASAC refinement
     -> Segmentation output head
  -> Highest-resolution output, or ordered deep-supervision outputs
```

FCVC replaces convolution operations in the encoder only. Decoder ordinary
convolutions, transposed convolutions and segmentation heads do not use FCVC.
The decoder holds an encoder reference for configuration information; this does
not add an encoder forward pass to the decoder computation.

The public interfaces preserve constructor signatures. Internal attention,
calibration and refinement computations are omitted from modules.py.
The preview does not substitute identity mappings or ordinary convolutions for
the omitted methods and must not be used to evaluate the proposed architecture.

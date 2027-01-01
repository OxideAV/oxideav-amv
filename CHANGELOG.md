# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the crate adheres
to [SemVer](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.13](https://github.com/OxideAV/oxideav-amv/compare/v0.0.12...v0.0.13) - 2027-01-01

### Other

- isolate AMV reference inputs across concurrent decodes

## [0.0.12](https://github.com/OxideAV/oxideav-amv/compare/v0.0.11...v0.0.12) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.0.11](https://github.com/OxideAV/oxideav-amv/compare/v0.0.10...v0.0.11) - 2026-11-07

### Other

- API hygiene: #[non_exhaustive] on growable records and enums, constructors + with_* builders
- edition 2024, MSRV 1.95

### Added

- `AmvHeader::new(width, height)` plus `with_*` setters for every field,
  `AmvWaveFormat::new(samples_per_sec)` (observed device shape) plus
  `with_*` setters, and all-field `new(..)` constructors for
  `ChunkIndexEntry`, `DecodedFrame`, `DecodedYuv420p` and `BudgetedFrame`.

### Changed

- edition 2024, MSRV 1.95.
- `#[non_exhaustive]`: enums `AmvDemuxerError`, `DurationConsistency`;
  structs `AmvHeader`, `AmvWaveFormat`, `ChunkIndexEntry`, `DecodedFrame`,
  `DecodedYuv420p`, `BudgetedFrame`. Build them with the new constructors
  instead of struct literals.

## [0.0.10](https://github.com/OxideAV/oxideav-amv/compare/v0.0.9...v0.0.10) - 2026-08-24

### Other

- device-profile matrix - every corpus-observed geometry x fps cell round-trips
- cross-profile registry-path equality + README cross-profile section
- fuzz finding #3 - hostile chunk-size dword drove a 1 GiB demuxer preallocation
- noel-profile encoder round-trip - full loop closes on the second device profile
- cross-profile codec conformance - noel §4a/§4b decode pinned to the trace totals
- graded duration cross-check + noel-son-lumiere container conformance suite
- settle the §4b step-index field width - one byte at +2, device byte at +3
- state the black-box-oracle contract without enumerated denials
- README - warm-started steady-state encode cost
- lambda warm start across frames in the rate-controlled encoder - 11x steady state
- de-link private items from public rustdoc
- README - RD rate-control planner, selectable chroma upsampling, fuzz findings
- fix two fuzz-found hostile-input crashes; drive triangle decode from the fuzzer
- selectable triangle chroma upsampling - 30x closer to the reference decode
- budget-search perf pass - shared enc tables, wider bracket, budget-fill early exit
- magnitude step-down candidates in the rate-distortion planner
- exact Lagrangian rate-distortion coefficient planning for the budgeted encode
- exact counting-sink size probe for the rate-control budget search
- README — refresh budgeted-encode cost figures after the cosine-table DCT
- precompute the DCT/IDCT cosine basis — 9x faster encode, byte-identical
- end-to-end registry pipeline test for the rate-controlled write path
- README — rate-control subsystem, muxer device-envelope validation, third fuzz target
- codec_decode fuzz target — entropy-level §4a/§4b decode + budgeted-encode round-trip
- rate_control_encode bench — budget search costs ~35% of a plain encode
- muxer enforces the §2/§3b device-profile envelope at open
- measured bitrate-vs-target fixture tests for the rate-controlled encode
- §4a wire rate control into the amv_video registry encoder via CodecParameters::bit_rate
- AmvRateController — stream-level bit-budget targeting for the video track
- §4a rate-controlled frame encode — budgeted 00dc payloads under device-fixed tables
- add CI / crates.io / docs.rs / MIT-license badges
- amv_video encoder emits frame-rate-aware packet time base
- demuxer declares amv_video so the pipeline auto-resolves the decoder
- registry-driven end-to-end codec validation on real comedian.amv
- §4a wire amv_video into the oxideav-core Decoder/Encoder registry
- §4a native YUV420P plane decode + encode (no RGB round-trip)
- §3b/§4b wire adpcm_amv into the oxideav-core Decoder/Encoder registry
- document the encoder subsystem in README + CHANGELOG + lib docs
- end-to-end encoder round-trip — decode→encode→mux→demux→decode on comedian.amv
- §4a RGB→00dc baseline-JPEG video encoder (device-table-locked, fixed-point round-trip)
- §4b PCM→01wb IMA-ADPCM audio encoder (decode-inverse, fixed-point round-trip)
- §4a decoder truncated-entropy robustness test at non-mod-16
- synthetic-entropy harness closes §4a non-mod-16 geometry gap
- declare decoded audio sample format (S16 mono) on the audio stream params
- §4b demux→PCM convenience AmvDemuxer::decode_audio_packet + end-to-end test
- demux→pixels convenience AmvDemuxer::decode_video_packet + end-to-end test
- §4a validate in-crate decoder vs black-box reference + all-frame sweep
- §4a in-crate baseline-JPEG decode of 00dc frames to RGB pixels
- §4b decode_audio_payload convenience + PCM end-to-end ffprobe validation
- §4a bottom-up orientation helper flip_rows_vertical + real-raster orientation pin
- §4a end-to-end decode-to-pixels validation via black-box JPEG decoder
- §4b AMV-IMA-ADPCM audio decode (standard IMA tables) + step-index-0 erratum
- §4b refined audio-preamble predictor/step-index split
- §4a reconstruct device-stripped JPEG header segments
- §4 demuxer-level 1:1 video:audio interleave cross-check
- §2 amvh reserved-span strict validation
- refresh to current status, drop per-round changelog cruft
- §4b audio-block padding-slack accessor

### Added

- **Device-profile matrix (`tests/device_profile_matrix.rs`).** The
  trace's corpus survey records the published 28-file corpus spanning
  96 × 64 / 128 × 96 / 128 × 128 / 160 × 120 at 8 / 10 / 12 / 16 fps;
  every cell of that observed parameter space now round-trips
  synthetically through encode → mux → strict open → demux → decode,
  checking the §2 fps wiring (`1e6 / fps`), the §4b per-block sample
  budget, interleave balance, the `Exact` duration grade and media
  fidelity (video MAE < 6 on gradient content, audio byte fixed point
  in every cell). The corpus's only non-mod-16 geometry (160 × 120,
  7.5 MCU rows) gets a dedicated bottom-band test proving the
  encoder's 16 × 16 edge-replication pad and the decoder's crop leak
  nothing into the half-covered MCU row.

- **Cross-profile registry-path test** — the `RuntimeContext`-resolved
  `amv_video` / `adpcm_amv` decoders match the direct free-function
  decode byte-for-byte on sampled real noel frames and blocks at the
  96 × 64 geometry, proving the registry path takes its geometry from
  `CodecParameters` rather than being silently comedian-shaped. README
  gains a cross-profile conformance section and records the third fuzz
  finding; the synthetic-geometry paragraph now cites the trace's
  real-bytes 160 × 120 confirmation instead of the closed "untested
  here" gap.

- **Noel-profile encoder round-trip
  (`tests/noel_encode_roundtrip.rs`).** The full decode → encode → mux →
  demux → decode loop closes on the second device profile: 2928/2928
  pairs re-encoded and re-muxed to a strict-open-valid AMV, video
  re-decode tracking the source below MAE 3/channel, audio byte-
  idempotent at the 16 fps block sizing (1378/1379-sample blocks).
  Profile-specific pins: the muxer's §2 duration patch writes the exact
  `2928 ÷ 16 = 3:03` derivation (grading `Exact` on re-demux) rather
  than reproducing the device's truncated `3:02`, and the re-encoded
  §4b headers carry the canonical `+0x02 = 0` / `+0x03 = 0` bytes — the
  decode is invariant to noel's `0xAA` device byte by construction.

- **Cross-profile codec conformance (`tests/noel_codec.rs`).** The §4a
  and §4b decodes established on `comedian.amv` hold unchanged on the
  second device profile: all 2928 noel video frames decode in-crate at
  96 × 64 under the identical Annex K tables (≥ 90 % coherent-content
  oracle), sampled frames track the black-box reference JPEG decoder
  within the comedian error envelope for both chroma filters, and the
  audio track decodes to the trace's exact totals — 4 035 189 mono
  samples = 183.00 s, **completely clip-free** (the reset-rule
  signature; honouring the preamble step-index field rails at 0.11 %
  per the trace's three-rule table), std tracking the recorded 5619 —
  with an independent `ffprobe` read-back of the wrapped WAV agreeing
  on 22 050 Hz / mono / ≈ 183.0 s.

- **Graded §2 duration cross-check + noel-profile container
  conformance.** `AmvDuration::consistency_with_frame_count` and
  `AmvDemuxer::duration_consistency_with_drained_frames` return the new
  `DurationConsistency` grade (`Exact` / `TruncatedByOneSecond` /
  `Mismatch`, with `is_device_conformant()`): the trace's §4b closing
  observation records that the noel profile's device writes its `amvh`
  duration truncated by one second (3:02 against a derived
  2928 ÷ 16 = 183 s = 3:03) — a genuine device-written shape the
  byte-exact boolean check rejects. The new `tests/noel_profile.rs`
  suite validates the full container surface against the second staged
  fixture: strict-sentinel open, 2928/2928 drain under the §4 1:1
  interleave to a trailer-bounded EOF, the §4b preamble survey pinned
  to the trace's table (`+0x03 = 0xAA` in all 2928 blocks, step index
  0…80 and in IMA range everywhere, non-zero in 2914 blocks, first
  block 0), §4a shape validation of all 2928 video payloads, and an
  indexed mid-stream seek matching the linear walk byte-for-byte.

### Changed

- **§4b preamble step-index field width settled — `initial_step_index()`
  is now `u8`** (was `i16`), per the trace's updated "`+2` is one byte,
  not the low half of an int16" ruling: `noel-son-lumiere.amv` carries
  `0xAA` at preamble `+0x03` in every one of its 2928 blocks, so a
  16-bit read at `+0x02` lands outside the IMA `[0, 88]` domain in
  every block (−21936…−21856 as an i16) — the exact trap the old
  accessor fell into. The new `AmvAudioPreamble::device_constant_byte()`
  surfaces `+0x03` separately (a per-file encoder-identifying constant:
  `0x00` comedian, `0xAA` noel), `step_index_in_ima_range()` now checks
  the one-byte field, and `IMA_STEP_INDEX_MAX` is `u8` to match. Unit
  tests pin the noel trap case (`state = 0xAA30_0005` splits to
  predictor 5 / step 0x30 / device 0xAA, in IMA range). Decode paths
  are unaffected — they already reset the step index to 0 per the
  settled §4b "emitted but must not be honoured" ruling, whose measured
  evidence (27.8× clip-rate inflation on comedian, clip-free → 0.11 %
  railing on noel when the field is honoured) now backs the doc
  comments in place of the older "gap" phrasing.

- **λ warm start across frames in the `amv_video` registry encoder** —
  the rate-controlled encoder now carries the previous frame's fitted
  Lagrangian price into the next frame's budget search
  (`encode_frame_yuv420p_with_budget_seeded`, a `#[doc(hidden)]`
  streaming internal): consecutive frames are near-identical, so the
  search typically collapses from the full bracket + bisection to one
  or two probes. Measured on the `rate_control_encode` bench, the
  binding steady-state encode drops **2.80 ms → 255 µs** (11×), with
  budget semantics untouched for any seed — a stale, absurd or invalid
  seed only changes where the search starts (unit-tested with seeds
  from 1e-30 to 1e30, NaN and negatives).

### Fixed

- **Fuzz-found hostile-input hardening #3: demuxer chunk-body
  preallocation.** A `00dc` / `01wb` chunk header claiming a multi-GiB
  body the stream does not carry made `read_video_packet` /
  `read_audio_packet` pre-allocate `vec![0u8; size]` before the first
  body byte was read — a 419-byte hostile file asked malloc for
  ~1 GiB (fuzz-found by this round's `demuxer_open` sweep after the
  target gained post-drain accessor coverage; the demuxer-side sibling
  of the earlier `decoded_sample_count` decode hardening). Chunk
  bodies are now read through a capped-prealloc bounded `take(size)`
  that grows only as real bytes arrive, so a hostile claim costs
  memory proportional to the bytes that actually exist and degenerates
  to the ordinary mid-body truncation path (graceful EOF + truncation
  flag — regression-tested at the fuzz artifact's exact size claim and
  at `u32::MAX`). Well-formed files take a single allocation, as
  before. The `parse` / `demuxer_open` fuzz targets now also drive the
  §4b refined-split accessors, the graded duration cross-check and the
  post-drain counters, with noel-derived corpus seeds.

- **Two fuzz-found hostile-input hardenings** (both pre-existing;
  surfaced by this round's bounded `cargo fuzz` sweep of all three
  targets):
  - `decode_audio_block` preallocated its output from the
    attacker-controlled §4b `decoded_sample_count` dword — a 14-byte
    hostile block claiming `u32::MAX` samples asked malloc for
    ~8.6 GiB. The preallocation is now capped by the body's real nibble
    budget (2 per byte); decoded output was always bounded, only the
    reserve trusted the claim.
  - `AmvDemuxer::open` divided by zero deriving stream durations when a
    hostile header carried an fps or `nSamplesPerSec` dword above
    1 000 000 (the µs-per-tick floor hit 0). The derivation now clamps
    to ≥ 1 µs/tick with i128 widening.
  Regression unit tests pin both; the `codec_decode` fuzz target
  additionally drives the new `ChromaUpsample::Triangle` decode path.

### Added

- **Selectable chroma upsampling for the RGB decode** —
  `ChromaUpsample::{Nearest, Triangle}` with the new entry points
  `decode_frame_with`, `decode_frame_from_payload_with` and
  `AmvDemuxer::decode_video_packet_with` (the existing `decode_frame`
  family keeps the nearest-neighbour default, so all fixed-point
  invariants are unchanged). The §4a device profile fixes everything on
  the wire but not the display-side interpolation filter; the new
  `Triangle` option is the centered separable triangle filter derived
  from 4:2:0 siting geometry (a chroma sample's center sits at luma
  `2i + 0.5`, giving per-axis weights 3/4 : 1/4, 2-D 9/3/3/1 in exact
  integer arithmetic, edge taps clamped to the visible plane so MCU
  padding is never read). Measured against the black-box reference
  decode of real `comedian.amv` frames the triangle decode lands at
  **MAE ≈ 0.04–0.05/channel** (nearest: ≈ 1.35) — the residual is
  reference integer fast-IDCT rounding only. Unit tests pin
  filter equality on uniform chroma across geometries and the exact
  3/4 : 1/4 blend at chroma-tile boundaries on both axes (the vertical
  case with the §4a bottom-up flip in play).

- **Rate-controlled video frame encode** — `encode_frame_rgb_with_budget`
  / `encode_frame_yuv420p_with_budget` (returning the new
  `BudgetedFrame`) encode a frame into a bare `00dc` payload of at most
  `max_payload_bytes`. The §4a device profile pins the quant / Huffman
  tables in the player, so the only rate lever that keeps the output
  decodable by the fixed tables is coefficient selection: each block
  plans every nonzero AC coefficient — keep at full level, **step its
  magnitude down** to a lower size-category boundary (`2^s − 1`, sign
  preserved), or drop it — minimizing `MSE + λ·bits` by an exact
  per-block Lagrangian rate–distortion dynamic program (distortion =
  squared dequantized error, which the DCT's orthogonality maps to
  pixel-domain MSE; rate = the true Annex K entropy cost including
  run/size coupling, ZRL splits, EOB placement and the smaller
  category's code + appended bits), and the price `λ` is bisected to
  the lightest plan that fits the budget. The DCT + quantization run
  once per frame; each `λ` probe re-plans the blocks and measures the
  exact payload size with an allocation-free counting entropy walk
  (byte stuffing included — the count is exact, not an estimate). A
  budget at or above the unconstrained size returns the byte-identical
  unconstrained payload; a budget below the frame's DC-only floor
  returns that floor with `within_budget == false` so stream-level
  controllers can carry the debt. Every budgeted payload remains a
  fully conforming §4a frame (strict-bind + decode covered by unit
  tests; on real `comedian.amv` content at a binding 60 % target the
  RD planner cut the worst sampled trim distortion from
  MAE ≈ 6.9/channel — the earlier zig-zag dead-zone ramp — to ≈ 4.9
  with keep/drop planning and ≈ 4.7 with magnitude step-down, at the
  same delivered rate).

- **`AmvRateController`** — stream-level video rate control: turns a
  target payload bitrate (`from_video_bitrate(bits_per_sec, fps)`) or a
  mean bytes/frame target (`from_bytes_per_frame`) into per-frame byte
  budgets for the budgeted encode, with a ±4-frame carry account
  (undershoot donates to later frames, forced overshoot borrows), a
  hard budget floor, and delivered-rate stats
  (`average_bytes_per_frame` / `achieved_bits_per_sec`). Audio needs no
  controller: the §4b IMA-ADPCM profile is format-fixed at 4
  bits/sample + the 8-byte preamble, so AMV rate control is video-only
  by construction.

- **`amv_video` registry encoder honors `CodecParameters::bit_rate`** —
  setting `bit_rate` (with a positive `frame_rate`, which the per-frame
  budget derives from; the factory rejects `bit_rate` without it) makes
  the trait-surface encoder drive every frame through the budgeted §4a
  encode under an `AmvRateController`, holding the emitted `00dc`
  payload stream to the requested bits/second. `bit_rate = 0` or unset
  keeps the historical unconstrained encode byte-for-byte. New unit
  tests pin the missing-frame-rate rejection, the zero/generous-budget
  unconstrained identity, and a measured half-natural-rate run whose
  average packet size holds the target while every packet stays
  decodable.

- **Measured bitrate-vs-target fixture tests** — `tests/rate_control.rs`
  re-encodes real `comedian.amv` frames under an `AmvRateController`:
  at a binding 60 %-of-device-rate target over a 300-frame window the
  delivered average holds the target from below at >85 % utilisation
  (measured: device 2275 B/frame → target 1365 → delivered ~1290,
  worst sampled MAE ≈ 6.9/channel vs the source decode); at a 2× target
  rate control is byte-for-byte the unconstrained encode. Skips when
  the fixture is not staged. A third, fixture-free test proves the full
  registry pipeline: `bit_rate` on `CodecParameters` → registry-resolved
  `amv_video` encoder → registry-opened `amv` muxer → strict demux —
  the written file holds the stream target (75–100 % utilisation),
  keeps the §4 1:1 interleave and the §2 packed duration, and every
  rate-controlled frame decodes through the registry decoder.

- **Muxer validates the §2 / §3b device-profile envelope at `open`** —
  zero video geometry (undecodable: the `00dc` bitstream carries no
  frame header), non-integer frame rates (the `amvh` body stores an
  integer fps + `1e6/fps` µs/frame; the old behaviour silently floored
  25/2 → 12, desyncing the written timing from the caller's clock),
  zero audio sample rates, and non-mono channel counts (the written
  `WAVEFORMATEX` derivations `nBlockAlign = 2` /
  `nAvgBytesPerSec = rate × 2` describe decoded 16-bit **mono** PCM,
  and the §4b codec is mono-only — a stereo count produced an
  internally inconsistent header) are now rejected with explanatory
  errors instead of being written. A new test also pins that the
  muxer's output passes the **strict** demuxer open (every §2/§3
  sentinel), not just the permissive one.

- **`rate_control_encode` bench** — Criterion A/B of the budgeted vs
  unconstrained frame encode on a textured 128×96 frame (the comedian
  geometry). Measured on the dev machine: unconstrained ≈ 644 µs,
  unbinding budget ≈ 661 µs (one extra entropy pass), fully binding
  budgets ≈ 798–861 µs — the whole ≤ 12-probe binary search costs
  ≈ 35 % of a plain encode because the DCT + quantization stage runs
  once and only the entropy pass repeats.

- **`codec_decode` fuzz target** — third `cargo-fuzz` harness covering
  the entropy-level machinery the container layers hand payloads to:
  both §4a frame-decode front doors under attacker-chosen geometry,
  the §4b audio decode (whose `decoded_sample_count` dword is fully
  attacker-controlled), and the budgeted §4a encode + its
  always-decodable round-trip at an attacker-chosen budget. 450 k+
  executions locally with zero findings; the two existing targets
  re-ran clean against the round's changes.

### Changed

- **DCT/IDCT cosine basis precomputed** — both the decoder's `idct_8x8`
  and the encoder's `fdct_8x8` evaluated `cos()` inside their innermost
  loops; the basis is now a shared 64-entry table built from the exact
  same f32 expression, so every entry (and therefore every output byte)
  is bit-identical — pinned by a `to_bits` equality unit test plus the
  existing fixed-point and fixture suites. Measured on the
  `rate_control_encode` bench: the unconstrained 128×96 encode drops
  ~89 % (≈ 644 µs → ≈ 71 µs); binding budgeted encodes drop ~68–70 %.

- **Encoder internals split into quantize → entropy stages** (no wire
  change: the unconstrained encode is byte-identical, pinned by the
  existing fixed-point and fixture round-trip tests). The zig-zag
  position scan in the AC walk now uses a precomputed inverse table
  instead of an O(64) linear search per coefficient.

- **Demuxer now declares the directly-decodable codec ids.** The video
  stream's `CodecParameters::codec_id` is the `amv_video`
  (`VIDEO_DIRECT_CODEC_ID`) direct codec rather than the generic `mjpeg`
  (`VIDEO_CODEC_ID`) pointer, so a `RuntimeContext` that has `register`-ed
  this crate resolves a working decoder for every stream straight from
  `demuxer.streams()` — the zero-config pipeline path. A generic `mjpeg`
  decoder cannot consume a bare `00dc` payload (its §4a tables are
  stripped), so the `mjpeg` id is reserved for the reconstruct-then-mjpeg
  route via `reconstruct_jpeg`. The muxer round-trip is unaffected (it
  routes by stream index and never reads the codec id), and the wire
  bytes are unchanged. New demuxer test asserts both stream ids resolve a
  registered decoder.

### Added

- **`amv_video` encoder emits frame-rate-aware packet timing.** The
  encoder's output packets now carry the `1/fps` time base derived from
  `CodecParameters::frame_rate` (the AMV stream clock the demuxer/muxer
  use) instead of a placeholder `1/1`, falling back to `1/1` only when no
  frame rate is set. New unit test pins the `1/12` base + pts/dts
  passthrough and the no-frame-rate fallback.

- **Registry-driven end-to-end codec validation** — a
  `registry_codec_path` integration test opens the real device-origin
  `comedian.amv` with the `AmvDemuxer`, resolves the `adpcm_amv` /
  `amv_video` decoder factories out of a `RuntimeContext`, and confirms
  the trait path produces the same YUV planes / PCM the direct free
  functions do on the same bytes — across a frame/block sweep and a
  bounded full demux→registry-decode walk of the interleaved stream.

- **`amv_video` registry codec surface** — the §4a table-stripped
  baseline-JPEG video codec is now driveable through `oxideav-core`'s
  `Decoder` / `Encoder` trait contract. A generic `mjpeg` decoder cannot
  consume a bare `00dc` payload (its quant / Huffman tables and scan
  geometry are stripped from the wire), so this registers under a
  dedicated `amv_video` id (`VIDEO_DIRECT_CODEC_ID`) rather than
  colliding with the `mjpeg` id `oxideav-mjpeg` owns. `AmvVideoDecoder`
  (one bare `00dc` payload → one YUV420P `VideoFrame`, geometry from the
  stream `CodecParameters`, intra-only / stateless) and `AmvVideoEncoder`
  (one YUV420P `VideoFrame` → one bare `00dc` payload, de-strides padded
  planes, flags every packet keyframe), re-exported as
  `make_video_decoder` / `make_video_encoder`. Capability record is
  `video + decode + encode + intra-only + lossy`, YUV420P. Backed by a
  new **native planar YUV420P path** — `decode_frame_yuv420p` /
  `encode_frame_yuv420p` (`DecodedYuv420p`) — that skips the lossy
  YCbCr↔RGB hop of the existing RGB front door; the shared
  entropy-coding loop is factored out so RGB and YUV encode reach the
  same §4a fixed point byte-for-byte. Twelve new unit tests (YUV planes →
  RGB equals the RGB path at mod-16 / non-mod-16 geometry; native-YUV
  re-encode == RGB-path payload; `amv_video` payload → frame shape;
  encode∘decode∘encode byte-stable with the keyframe flag; padded-stride
  == tight-stride encode; geometry / plane-count / length rejection;
  EOF / NeedMore) plus a registry round-trip test through
  `RuntimeContext`.

- **`adpcm_amv` registry codec surface** — the AMV intrinsic audio codec
  (trace §3b / §4b) is now driveable through `oxideav-core`'s
  `Decoder` / `Encoder` trait contract, not just the direct
  `decode_audio_payload` / `encode_audio_payload` functions.
  `register_codecs` installs a real `adpcm_amv` `CodecInfo` with both
  decoder and encoder factories (previously a no-op placeholder), so the
  audio stream the demuxer emits resolves through the registry /
  pipeline `make_decoder` path. New `AmvAudioDecoder` (one `01wb`
  payload → one mono S16 `AudioFrame`, stateless per §4b block re-seed,
  `reset` drains) and `AmvAudioEncoder` (one S16 frame → one `01wb`
  payload, output params declare mono / 22 050 Hz / S16 for the muxer),
  re-exported as `make_audio_decoder` / `make_audio_encoder`. Capability
  record is `audio + decode + encode + lossy`, mono, 22 050 Hz max.
  Eight new unit tests (mono/format gating, trait decode == direct
  decode, encode∘decode∘encode byte-stable fixed point, EOF / NeedMore
  drain semantics) plus a registry round-trip test that builds both
  factories through `RuntimeContext`.

- **AMV encoder subsystem** — the device-table-locked write side that
  makes an AMV file round-trip decode → encode → mux → demux → decode.
  Three pieces, each the byte-inverse of an existing decode path:
  - §4a **video encode** — `encode_frame_rgb(width, height, rgb)` /
    `encode_frame(&DecodedFrame)` (re-exported at the crate root) turn an
    upright RGB raster into a bare `00dc` payload (`FF D8` + byte-stuffed
    entropy + `FF D9`), the inverse of `decode_frame`. The device profile
    is locked to §4a: Annex K K.1/K.2 quant + K.3/K.4 Huffman (shared from
    `jpeg_reconstruct`, not duplicated), 4:2:0 sampling (4 luma + Cb + Cr
    per 16×16 MCU, chroma box-averaged 2×2), a single interleaved scan,
    bottom-up DIB coded order (inverse of the decoder's vertical flip),
    BT.601 RGB→YCbCr (inverse of the decoder's `ycbcr_to_rgb`), a forward
    8×8 DCT (transpose of the decoder's IDCT), round-to-nearest quant, and
    canonical T.81 Huffman *encode* tables built from the same
    `BITS`/`HUFFVAL` lists the decoder walks. Edge pixels replicate into
    the MCU pad so non-mod-16 geometry codes cleanly. The output passes the
    decoder's strict §4a no-internal-markers bind; a smooth image
    round-trips at MAE < 8/channel; encode∘decode is a stable JPEG fixed
    point on synthetic content (re-encoding the decoded raster reproduces
    identical bytes). Nine new unit tests (canonical Huffman codes, EXTEND
    magnitude round-trip, fDCT∘IDCT identity, flat-frame colour,
    fixed-point stability, structure-preservation MAE, strict-bind
    acceptance, non-mod16 geometry, geometry/length rejection).
  - §4b **audio encode** — `encode_audio_payload(samples)` /
    `encode_audio_nibbles(samples)` (re-exported at the crate root) turn
    16-bit mono PCM into a complete `01wb` payload (8-byte §4b preamble +
    nibble body), the inverse of `decode_audio_payload`. Standard IMA/DVI
    forward step: the encoder tracks the decoder's *reconstructed*
    predictor (not the original PCM) so the two never drift; the first
    sample is written as the §4b header `int16` predictor seed, the `+0x02`
    `initialStepIndex` is emitted as `0` (the decode-verified reset value),
    and nibbles pack low-first. Decode∘encode is the canonical IMA fixed
    point — re-encoding decoded output reproduces identical bytes — and on
    real frames is **byte-idempotent for all 1116 blocks**. Ten new unit
    tests (table parity, seed round-trip, low-first packing, ceil-half body
    length, odd-count length preservation, fixed-point stability,
    slow-sine MAE bound, manual-split parity, empty input).
  - **End-to-end round-trip** (`tests/encode_roundtrip.rs`) — a real
    `comedian.amv` decoded, re-encoded with both encoders, re-muxed through
    `AmvMuxer`, then re-demuxed and re-decoded entirely through the crate's
    public surface (no external binary). Asserts the re-muxed file is a
    valid AMV (RIFF `AMV `, zeroed sizes, `AMV_END_` trailer, §2 duration
    patched to 1:33), the re-demux recovers 1116/1116 paired chunks with a
    balanced §4 interleave, video re-decode tracks the source decode at
    MAE < 3/channel (globally stable — the float forward DCT is not
    bit-exact on high-frequency content), audio re-decode is byte-identical
    to the source decode for every block, and the loop converges
    (second-generation video MAE does not exceed the first; aggregate coded
    size stays within 1 %). (+19 lib tests, 236 → 255; +1 integration test.)

- §4a **non-multiple-of-16 frame-geometry coverage** — a self-contained
  synthetic-entropy unit harness in `src/jpeg_decode.rs` closes the trace
  §4a gap *"behaviour for non-multiple-of-16 dimensions is untested
  here"*. With no external fixture or JPEG encoder it hand-builds a bare
  `00dc` entropy stream from the public Annex K Huffman codes the decoder
  already uses (an MSB-first bit writer that re-applies JPEG `FF`→`FF 00`
  stuffing, the inverse of the decoder's `BitReader`) and decodes it back
  through `decode_frame_from_payload`. Two tests:
  `synthetic_decode_crops_correctly_at_non_mod16_geometry` decodes a
  uniform-DC stream at 17×17 / 20×12 / 33×9 / 1×1 / 96×64 / 96×65 and
  asserts the cropped raster is flat everywhere (no 16×16-MCU padding
  leaks into the W×H crop), and
  `synthetic_per_mcu_ramp_pins_crop_position_and_flip_non_mod16` decodes a
  per-MCU DC ramp (each MCU bumps the luma predictor `+1`, fingerprinting
  its raster index into a flat tile) and checks every pixel against the
  expected MCU→pixel mapping, pinning the crop *position* and the §4a
  bottom-up flip at widths/heights that cross MCU boundaries mid-tile.
  The comedian fixture (128×96, both mod-16) cannot exercise this path.
  A third test, `synthetic_truncated_entropy_decodes_without_panic_at_non_mod16`,
  cuts a valid synthetic entropy stream at a spread of points and re-caps
  it with EOI, asserting the §4a decoder still yields a full-geometry
  raster without panic or error — the `BitReader` zero-pads the partial
  final MCU past end-of-data — robustness for real, possibly damaged,
  device files at a non-mod-16 geometry. (+4 lib tests, 232 → 236.)

- Audio stream `CodecParameters` now describe the decode output —
  `sample_format = SampleFormat::S16` and `channel_layout` (mono) are
  set on the audio `StreamInfo`, matching the 16-bit signed mono PCM the
  in-crate §4b decode (`decode_audio_packet` / `decode_audio_payload`)
  emits and the §3b `WAVEFORMATEX` `wBitsPerSample = 16` declares. A
  downstream consumer sizing an output buffer no longer special-cases a
  `None` sample format. (The on-disk `01wb` payload is 4-bit ADPCM
  nibbles, but the params describe the decoded stream they front.)

- §4b demux→PCM one-call convenience — new
  `AmvDemuxer::decode_audio_packet(&packet)`, the audio mirror of the
  existing `decode_video_packet`: it runs the in-crate AMV-IMA-ADPCM
  decoder (`decode_audio_payload`) over an audio `Packet`'s raw `01wb`
  payload (the 8-byte §4b preamble plus the nibble body) and returns the
  decoded mono 16-bit samples, rejecting a non-audio packet. This
  completes the symmetric demux→pixels / demux→PCM public surface a
  consumer drives to get media out of an AMV file without touching the
  free functions. A new integration test
  (`demuxer_decode_audio_packet_yields_pcm` in `tests/decode_audio_pcm.rs`)
  drives the whole `comedian.amv` audio track through the demuxer and the
  convenience, asserting the 1116-block / 2 050 650-sample result is
  byte-identical to the free-function `decode_audio_payload` path and that
  a video packet is rejected.

- §4a end-to-end **decode-to-pixels** validation — a new integration test
  (`tests/decode_to_pixels.rs`) proves the milestone the §4a JPEG-marker
  reconstruction was built for: a real `comedian.amv` `00dc` frame, run
  through `reconstruct_jpeg_from_payload`, decodes to a *coherent pixel
  raster*. The crate stays container-only (no DCT/Huffman decode lives here);
  the reconstructed standards-conforming baseline JPEG is handed to a
  **black-box JPEG decoder binary** (`djpeg` from libjpeg, falling back to
  `magick`) exactly as the trace §4a reconstruction oracle prescribes — clean
  decode with no premature-end-of-data error (the decoder exits 0, confirming
  the hardcoded 4:2:0 MCU geometry matches the bit budget of the verbatim
  Annex-K tables) plus a coherent-natural-image check (luma std and vertical
  total-variation thresholds). The three first frames decode to 128 × 96
  rasters with luma std 34.9 and vertical TV 10.6 — matching the trace's
  ~8.8 4:2:0 figure, where a wrong 4:1:1 sampling or wrong tables would desync
  or scramble. The test skips automatically when no JPEG decoder binary is on
  `PATH`. No decoder *source* is read; the validator is an opaque process.

- §4a **bottom-up orientation** helper — new `flip_rows_vertical(pixels,
  height, bytes_per_row)` (re-exported at the crate root) is the documented
  blit-time correction for the §4a orientation note: *"the decoded raster
  comes out vertically mirrored; a single vertical flip yields the upright
  natural image … consistent with the `dc` ('DIB') chunk convention (bottom-up
  DIB row order)."* It reverses whole rows in place for any interleaved pixel
  format (RGB/RGBA/grayscale/packed YCbCr), so a consumer that decodes the
  reconstructed JPEG applies it once to get the upright image. Kept out of
  `reconstruct_jpeg` (which must stay byte-faithful to a standard JPEG) — it is
  a post-decode transform, not a codec table. Six new unit tests pin the
  exact top↔bottom row swap, the involution (double-flip identity), odd-height
  middle-row preservation, single-row / empty no-ops, and the geometry-mismatch
  panic; the decode-to-pixels integration test additionally applies it to a
  *real* decoded raster and pins that the upright top row equals the mirrored
  bottom row and that a second flip restores the decoder output.

- §4b whole-payload audio decode + **PCM end-to-end** validation — new
  `decode_audio_payload(payload) -> Result<Vec<i16>, AmvDemuxerError>`
  (re-exported at the crate root) is the audio counterpart of
  `reconstruct_jpeg_from_payload`: it takes a full `01wb` leaf-chunk payload
  (the §4b 8-byte preamble **plus** body), parses the preamble off the front
  and decodes the rest, removing the manual `AmvAudioPreamble::parse` +
  `&payload[AMV_AUDIO_PREAMBLE_LEN..]` slice every consumer would repeat. A
  new integration test (`tests/decode_audio_pcm.rs`) drives the whole
  `comedian.amv` audio track through it into one contiguous 16-bit mono PCM
  buffer (2 050 650 samples), wraps it in a standard WAV, and cross-checks it
  with a **black-box `ffprobe`** — which independently reads back 22 050 Hz,
  mono, **93.000 s** (matching the §2 container 1:33). The probe is an opaque
  validator; no audio-tool source is read, and the test skips when `ffprobe`
  is absent. Three new unit tests pin the convenience against the manual split,
  the preamble-only empty case, and the short-preamble rejection.

- §4b AMV-IMA-ADPCM audio decode — new `decode_audio_block(&AmvAudioPreamble,
  compressed_body) -> Vec<i16>` (re-exported at the crate root) turns the
  nibble-packed body of an `01wb` block into the 16-bit PCM mono samples the
  §3b `WAVEFORMATEX` declares — the audio counterpart of the §4a
  `reconstruct_jpeg` wire-format helper. Per the freshly-staged trace §4b
  "IMA step / index tables — STANDARD" subsection the codec is **standard**
  IMA/DVI ADPCM: the 89-entry step-size table (7, 8, 9, … 27086, 29794, 32767)
  and the 8-entry index-adjust table `{-1,-1,-1,-1,2,4,6,8}` are the canonical
  IMA tables, used unmodified (carried as `const` arrays since `docs/` is not
  part of the published crate). The decode applies the trace's verbatim
  recurrence — `diff = step>>3`, plus `step>>2` / `step>>1` / `step` for nibble
  bits 0 / 1 / 2, sign from bit 3, predictor clamped to int16, step index
  clamped to `[0, 88]` — unpacks nibbles **low-nibble-first** (standard IMA
  byte order), and keeps exactly `decoded_sample_count` outputs (stopping early
  on a truncated body, matching the demuxer's §4c truncation tolerance). Each
  block is **self-contained**: the predictor is re-seeded from the header
  `int16` (`AmvAudioPreamble::initial_predictor`) and the step index is reset to
  0 at block start (no state carries across blocks). A real-fixture test decodes
  all 1116 blocks of `comedian.amv` to **2 050 650 mono samples = exactly
  93.0 s at 22 050 Hz** (matching the §2 container duration, 1:33) with a
  sub-0.1 % ±32768 clip rate — the trace §4b decode-sanity result (0.024 %; a
  wrong decode runs at 0.6 %+). **Empirical correction to trace §4b:** the
  "refined header layout" reports preamble `+0x02` as "always `00 00`", but it
  is in fact non-zero in some blocks of the staged fixture (e.g. `30` at audio
  block 50). The validated decode resets the step index to 0 regardless — as
  the trace's own §4b gap note prescribes ("treating header +2 as the step
  index made the output worse") — and a regression test pins that an
  `initial_step_index() == 30` preamble still decodes its first nibble at step
  index 0; feeding `+0x02` in instead inflates the fixture clip rate ~27×
  (0.024 % → 0.64 %). Twelve new unit tests cover the canonical-IMA table
  values, the per-nibble recurrence worked example, the index-never-negative
  and index/predictor clamp bounds, low-nibble-first ordering, output
  truncation to `decoded_sample_count`, short-body / empty-body handling,
  predictor re-seeding, the step-index-0-reset correction, and the full
  fixture decode-sanity pin. Decode-adjacent wire glue only — the heavyweight
  image DCT/Huffman decode stays the downstream `mjpeg` codec's job. Suggested
  docs erratum: §4b "8-byte block header layout (refined)" should soften
  "always `00 00`" for `+0x02` to "0 in the first blocks surveyed; non-zero in
  later blocks (e.g. 30); the validated decode resets the step index to 0
  regardless".

- §4b refined audio-preamble split — new `AmvAudioPreamble::initial_predictor()
  -> i16`, `initial_step_index() -> i16`, and `step_index_in_ima_range() ->
  bool` accessors surface the trace's §4b "8-byte block header layout
  (refined)" subsection. That refinement re-reads the first dword the existing
  raw `state: u32` field carries verbatim and establishes it is **not** a block
  index — "values for blocks 0–7 are `0, 1, -9, 8, 1, -2, -4, 5`
  (non-monotonic)" — but two packed signed 16-bit fields: an `initialPredictor`
  ADPCM seed at preamble `+0x00` and an `initialStepIndex` at `+0x02`
  ("always `00 00`" in both staged fixtures; each block re-seeds the predictor
  and resets the step index to 0, no state carries across blocks).
  `initial_predictor()` returns the low 16 bits of `state` reinterpreted as a
  signed `i16` (little-endian byte order preserved); `initial_step_index()`
  returns the high 16 bits. `step_index_in_ima_range()` range-checks the step
  index against the canonical IMA/DVI-ADPCM `[0, 88]` table bound (the §4b
  "89-entry step-size table … index clamped to `[0, 88]`"), exposed as the new
  public `IMA_STEP_INDEX_MAX = 88` constant; the actual IMA step/index tables
  and the nibble-to-PCM decode itself stay the downstream `adpcm_amv` codec's
  job under the container's no-decode contract. The raw `state: u32` field is
  unchanged (callers predating the refinement, or wanting the whole dword, are
  unaffected). Five new unit tests pin the all-zero first-block split, the
  signed-predictor worked example for blocks 0–7, a little-endian round-trip
  parsed straight off an `01wb` payload (predictor `-9`), the `[0, 88]` IMA
  range bound (0 and 88 in range; 89 and `-1` out), and the
  `IMA_STEP_INDEX_MAX == 88` constant. Container-format parse only; no decode.

- §4a JPEG header reconstruction — new `reconstruct_jpeg(&AmvVideoFrame)`
  and convenience `reconstruct_jpeg_from_payload(&AmvHeader, &[u8])`
  splice the device-stripped marker segments back into a bare `00dc`
  video frame, producing a standards-conforming baseline JFIF/JPEG that a
  generic JPEG/MJPEG decoder accepts unchanged. The AMV encoder removes
  the `DQT` / `SOF0` / `DHT` / `SOS` segments from every frame (on disk a
  `00dc` payload is `FF D8` + bare entropy data + `FF D9`); per the trace
  §4a reconstruction proof the player hardcodes the JPEG Annex K example
  tables verbatim and unscaled, so the reconstructor inserts: a `DQT`
  with quant K.1 (luma `Tq=0`) / K.2 (chroma `Tq=1`) emitted in zig-zag
  order (T.81 §B.2.4.1); a baseline `SOF0` at the §2 `amvh` resolution,
  8-bit, 3-component, **4:2:0** sampling (luma `2×2`, chroma `1×1`); a
  single `DHT` carrying Huffman K.3/K.4 luma+chroma DC+AC with class /
  destination `00 10 01 11`; and one interleaved `SOS` with full spectral
  selection `Ss=0 Se=63 Ah=0 Al=0`. The SOI/EOI are reused from the
  payload and the entropy-coded bytes are copied through byte-for-byte —
  no DCT, Huffman walk or dequantisation is performed (image decode stays
  the codec crate's job). All Annex K table values are the public
  ITU-T T.81 examples transcribed from the clean-room
  `docs/image/jpeg/tables/*.csv` extracts the trace §4a cites by name.
  Nine new tests cover the marker order/lengths, the zig-zag emission,
  4:2:0 SOF0 geometry, the four-table DHT, the SOS scan, verbatim entropy
  preservation, and a real-fixture reconstruction of `comedian.amv`'s
  first frame to a complete baseline JPEG pinned to the §4a entropy head.

- §4 demuxer-level 1:1 video:audio interleave cross-check — new
  `AmvDemuxer::audio_blocks_emitted() -> u64` surfaces the count of
  `01wb` audio **blocks** (chunks) the `movi` walk has drained, the
  chunk-count companion to the existing `video_frames_emitted()` (which
  the audio `pts` accumulator, a *sample* count, could not provide), and
  `AmvDemuxer::movi_interleave_balanced() -> bool` ties the two together
  via the trace's §4 strict 1:1 video-first pairing rule ("1116 `00dc`
  then 1116 `01wb`, perfectly paired"; §5 hierarchy "strict 1:1,
  video-first"). After a clean trailer-bounded drain the `01wb` and
  `00dc` counts are equal, so a truncation that cut the device off after
  a trailing `00dc` but before its paired `01wb` surfaces as an imbalance
  (`video_frames_emitted() - audio_blocks_emitted() == 1`) — the same
  unpaired-trailing-video signal the free-function
  `validate_movi_interleave` reports, but computed streaming over the
  walk **without** buffering the entire chunk-kind sequence into a `Vec`
  the way that function requires. The new counter mirrors the audio-PTS
  counter's lifecycle exactly: it is rewound / fast-forwarded with the
  cursor by `seek_to` (linear and indexed paths), preserved across
  `build_chunk_index`, and a new `ChunkIndexEntry::audio_blocks_before`
  field lets an indexed seek snap it to the target without re-walking;
  the indexed past-end case derives the count exactly (unlike the
  unrecoverable last-block sample count) so `movi_interleave_balanced`
  stays correct after a seek beyond the last chunk. Six new unit tests
  pin the streaming count, the at-pair-boundary-only `true` window, the
  full-drain balance, the truncated-trailing-video imbalance, the
  linear-seek rewind, and the indexed-seek + past-end + index-entry
  monotonic `audio_blocks_before` cases.

- §2 `amvh` reserved-span strict validation — `AmvDemuxer::open_strict`
  (via `AmvPrelude::parse_strict`) now enforces the trace's §2 "reserved
  / zeroed (7 dwords)" annotation for the 28 bytes between
  `dwMicroSecPerFrame` (+0x00) and `width` (+0x20). This was the one §2
  invariant strict mode did not cover: `AmvHeader::parse` discards that
  span (it reads only the four carry-data dwords) so `validate_sentinels`
  — which only sees the parsed struct — could not check it, leaving a gap
  alongside the §3 strh/strf all-zero checks already in `parse_strict`.
  The new check runs against the raw prelude slice (the same
  `require_all_zero` helper the §3 bodies use) and surfaces an
  `InvalidData` error naming the offending file offset. The permissive
  `AmvDemuxer::open` path is unchanged; strictness stays opt-in. Two new
  unit tests pin head (file 0x24, the first reserved dword) and tail
  (file 0x3F, the last reserved byte before `width`) corruption rejects,
  confirming the whole span is covered; the existing synthetic / fixture
  strict-accept tests continue to pass (the device profiles leave the
  span zero).

## [0.0.9](https://github.com/OxideAV/oxideav-amv/compare/v0.0.8...v0.0.9) - 2026-05-18

### Added

- §4b audio-block padding-slack accessor — new
  `AmvAudioPreamble::body_padding_slack(total_payload_len) -> Option<u64>`
  quantifies the trace's "occasionally 930" padded-block case: it returns
  `Some(0)` for the exact nibble budget (`8 + ceil(decoded_sample_count / 2)`
  = the 927-byte common case), `Some(n)` for `n` trailing padding bytes
  past that budget (the §4b 930-byte block reports `Some(3)`), and `None`
  for a payload shorter than the budget (a clipped / truncated block) or
  below the 8-byte preamble — saturating-safe, no panic, no underflow
  wrap. It is the signed companion to the boolean
  `is_consistent_with_body_len` (whose `true` set is exactly this helper's
  `Some(0)` set): a recovery / inspection pass can now tell *how* a block
  deviates — padded vs. clipped — instead of only *that* it does, and can
  recover the padded slack directly. Five new unit tests pin the exact /
  padded-930 / short / sub-preamble cases plus an agreement sweep across
  odd / even / zero sample counts against `is_consistent_with_body_len`;
  the `parse` fuzz target drives the new accessor with both the slice
  length and an attacker-chosen total length.

- §2↔§4 header / walk duration cross-check on the demuxer — new
  `AmvDemuxer::video_frames_emitted() -> u64` surfaces the count of
  stream-0 video chunks the `movi` walk has drained (the value the
  demuxer already tracks for PTS stamping, incremented by exactly one
  per `00dc` chunk), and `duration_consistent_with_drained_frames() ->
  bool` ties it back to the §2 `amvh` packed-byte duration via the
  trace's central header↔payload invariant ("1116 frames ÷ 12 fps =
  93 s = 1:33", §2). The cross-check is the demuxer-level companion to
  the existing `AmvDuration::is_consistent_with_frame_count` free
  function: that takes a caller-supplied frame count, whereas the new
  method feeds it the count the walker actually drained, so after a full
  forward drain a caller can confirm in one call that the device-written
  duration agrees with the chunks that landed. On a truncated file the
  header still records the device's intended full duration while the walk
  only reached the surviving chunks, so the cross-check returns `false`
  — the signal a recovery tool needs to decide whether to re-stamp the
  header. Four new unit tests pin the per-chunk count tracking, the
  matching (1116 frames / 1:33) and deliberately mismatched (3 frames /
  1:33) synthetic cases, and a real `comedian.amv` fixture drain that
  confirms its 1116-frame walk agrees with the packed `1:33` duration.
- §4c trailer-offset cross-check on the demuxer — new
  `AmvDemuxer::trailer_offset() -> Option<u64>` records the absolute
  file offset at which the `AMV_END_` ASCII trailer is observed when the
  `movi` walk terminates cleanly (via `next_packet` or the linear
  `seek_to` path). Because all RIFF / LIST sizes are zeroed and there is
  no `idx1` index (§1 quirks), this trailer is the *only* byte-bound the
  stream carries (§4c), and the §4 no-padding proof turns on its exact
  position. The companion `trailer_matches_eof(stream_len) ->
  Option<bool>` applies that proof: a clean `8 + size` walk lands the
  trailer at `stream_len − 8` (the trailer is the file's final 8 bytes).
  The accessor stays `None` for a stream drained by truncation (the
  trailer never landed), so together with `is_truncated()` it classifies
  all three terminal states — still walking, clean trailer EOF, or
  truncated EOF. Four new unit tests pin the clean-EOF offset and the
  `stream_len ± 1` match/mismatch, the truncation `None` case, and the
  `seek_to`-past-end recording path; the `comedian.amv` fixture walk now
  additionally pins the §4 worked example directly — trailer at
  `0x348E31`, EOF at `0x348E39`, `trailer_matches_eof` true.
- Criterion benchmark suite (depth-mode round) — four self-contained
  bench binaries under `benches/` that A/B the container hot paths, each
  synthesising its input in-bench through the crate's **public**
  `AmvMuxer` write path (no committed fixture file). `demux_drain` opens
  and walks a 1116-pair file to the §4c `AMV_END_` trailer via
  `AmvDemuxer` + `Demuxer::next_packet` (the 8-byte chunk-header parse,
  §4 no-padding `8 + size` advance, per-stream PTS accounting);
  `build_index` benches `build_chunk_index` (the Seek-skip-bodies offset
  table walk); `indexed_seek` measures a 10-target seek spread on the
  binary-search-backed `seek_to_via_index` path **and** the linear
  disk-walking fallback in one group, quantifying the index payoff
  (~7× on the local run: ~7.0 µs indexed vs ~49.4 µs linear);
  `mux_write` benches the full `write_header` + 1116-pair `write_packet`
  + `write_trailer` write path. A shared `benches/common/mod.rs` carries
  the muxer driver (an `Arc<Mutex<Cursor<Vec<u8>>>>`-backed `WriteSeek`
  so the bytes survive the muxer's `Box<dyn WriteSeek>` type erasure)
  and the `comedian.amv` `StreamInfo` pair. Bench-only; no `src/` change.
- §4a typed video-frame binding surface — new `AmvVideoFrame<'a>`
  (`src/video.rs`) binds the §2 `amvh` stream geometry to a validated
  `00dc` payload, the hand-off type a future AMV video decoder will
  consume. Per trace §4a the `00dc` bitstream carries **no** frame
  header of any kind (no quantization-table, Huffman-table, frame or
  scan marker segments — those parameters are hardcoded in the
  player's decoder) so the resolution exists *only* in the §2 header;
  the binding makes that dependency explicit and type-safe.
  `AmvVideoFrame::bind(header, body)` validates non-zero §2 geometry
  plus the §4a SOI / EOI bracket (via the existing
  `validate_video_payload_shape`); `bind_strict` additionally runs the
  §4a no-internal-markers scan. Accessors: `width()` / `height()` (§2
  body offsets +0x20 / +0x24), `body()` (full bracketed payload),
  `entropy_coded()` (the window strictly between SOI and EOI — §4a
  "immediately after SOI the bytes are entropy-coded data"), and
  `is_keyframe()` (always `true` — §4a "Every frame is a keyframe",
  intra-only). Nine new unit tests cover the minimal 4-byte bracket
  bind, entropy-window slicing against the §4a worked-example bytes,
  missing-SOI / missing-EOI / sub-minimum rejects, zero-width /
  zero-height geometry rejects, the strict-bind internal-marker
  reject vs. plain-bind accept, and byte-stuffing (`FF 00`)
  acceptance under the strict scan. A new
  `comedian_fixture_strict_binds_all_1116_video_frames` integration
  test parses the §2 `amvh` straight from the staged fixture bytes,
  walks the `movi` payload with `MoviPayloadIter`, and strict-binds
  every `00dc` chunk: 1116 frames bound, all 128 × 96, all keyframes,
  first three payload sizes pinned to the §4 chunk table
  (1633 / 1627 / 1625), and frame 0's entropy window pinned to
  `1633 − 4 = 1629` bytes beginning `E6 49 A6 93` (the §4a hexdump).
  The actual entropy decode remains out of reach of the staged trace:
  `amv-container-trace.md` §4a records that the tables / scan
  parameters are device-hardcoded but does not enumerate them.

- §4b 4-bit-per-sample nibble-budget helpers on `AmvAudioPreamble` —
  new `nibble_body_len() -> u64` returns the expected compressed-body
  byte count for the block's declared `decoded_sample_count` under the
  trace §4b nibble-packing relation (each mono sample is one 4-bit
  nibble, two per byte, so `body = ceil(decoded_sample_count / 2)`),
  reproducing the trace's recorded `ceil(1837 / 2) = 919` for the
  comedian first block. Companion
  `is_consistent_with_body_len(total_payload_len) -> bool` cross-checks
  a full `01wb` payload length against the budget — `true` when
  `total_payload_len == AMV_AUDIO_PREAMBLE_LEN + ceil(decoded_sample_count
  / 2)` (i.e. `8 + 919 = 927` for the comedian first block), `false`
  otherwise, including a saturating-safe `false` on a sub-preamble
  length rather than panicking on the underflow. Useful for a
  truncation-recovery / sanity pass that wants to flag an `01wb` block
  whose declared sample count is inconsistent with the bytes that
  actually landed — a body clipped mid-write short of the nibble
  budget its preamble promises. Eleven new unit tests cover the
  comedian first-block exact match (`1837 → 919`), even / odd / zero
  sample-count round-up cases, the full-payload `927`-byte accept, the
  one-short / one-over rejects (the relation is exact, not a lower
  bound), the sub-preamble + exactly-preamble boundary cases, and a
  `nibble_body_len`-vs-`is_consistent_with_body_len` cross-pin across
  seven sample counts. A new
  `comedian_fixture_audio_blocks_nibble_budget` integration test walks
  the staged `comedian.amv` `movi` payload, pins the first audio block
  exactly to the §4b worked example (`1837` samples / `927`-byte
  payload / `919`-byte nibble body), and asserts the majority of the
  1116 audio blocks satisfy the nibble budget — a trace-faithful loose
  lower bound that respects the doc's "927 bytes, occasionally 930"
  note (the padded outliers correctly miss the exact relation). The
  `parse` fuzz target now drives both helpers against
  attacker-controlled `decoded_sample_count` / `total_payload_len`
  pairs to confirm no overflow or panic.

- §4 typed chunk-payload iterator — new `MoviPayloadIter<'a>` walks
  an in-memory `movi`-body byte buffer (the bytes between the
  `LIST <size> 'movi'` opener and the §4c `AMV_END_` trailer) and
  yields one `MoviPayload<'a>` per chunk as `Video { chunk_offset,
  body }`, `Audio { chunk_offset, preamble, body }` (with the §4b
  8-byte preamble already parsed via `AmvAudioPreamble::parse`), or
  `Other { chunk_offset, tag, body }` for any FOURCC outside the
  observed `00dc` / `01wb` set. The iterator advances by exactly
  `8 + size` per chunk under §4's no-padding rule, terminates cleanly
  on an end-of-buffer landing, and latches a done flag after the
  first error so a malformed stream surfaces a single typed error
  rather than panicking or silently terminating mid-walk. Error
  variants cover the three §4 truncation modes observed in the trace
  doc: trailing window with `<8` bytes left for a chunk header, a
  chunk whose declared body size runs past the buffer, and an `01wb`
  payload shorter than the 8-byte preamble. The new
  `MoviPayload::kind()` accessor returns a `ChunkKind` so the typed
  iterator's output can be fed directly into the existing
  `validate_movi_interleave` validator without re-walking the bytes;
  `MoviPayload::body()` and `MoviPayload::chunk_offset()` are
  convenience accessors over the per-variant fields. Ten new unit
  tests in `parse::tests` cover the empty-buffer no-yield path, the
  single video + audio pair walk (with cursor accounting), the §4
  no-padding-on-odd-sized-payload invariant (verifying the cursor
  doesn't word-align even though both body lengths are odd), an
  unknown-FOURCC `Other` surface, trailing-truncation error +
  latched-done re-surface, declared-size overrun error, audio
  preamble shorter than `AMV_AUDIO_PREAMBLE_LEN` error, a three-pair
  walk whose collected kinds satisfy `validate_movi_interleave`, an
  `AmvAudioPreamble` round-trip match against independent parse, and
  a `body()`-accessor-matches-field cross-check. A new
  `comedian_fixture_movi_payload_iter_walks_2232_chunks` integration
  test in `demuxer::tests` loads the staged `comedian.amv` fixture,
  locates the `movi` FOURCC, slices off the §4c 8-byte `AMV_END_`
  trailer, and walks the iterator to confirm the §4 worked example
  end-to-end: 1116 + 1116 = 2232 chunks under the strict video-first
  alternation, no `Other` tags surface, the first video body is 1633
  bytes (size `0x661`), the first audio preamble carries
  `decoded_sample_count = 1837` (= `22_050 ÷ 12`), and the cursor
  lands cleanly on the end of the movi-body slice (i.e. 8 bytes
  before EOF in the original file).

- §4 strict 1:1 video-first interleave validator — new
  `validate_movi_interleave` free function (also re-exported at the
  crate root) that walks a `&[ChunkKind]` sequence and confirms the
  trace doc's §4 invariants: even-indexed chunks carry `00dc` video
  frames, odd-indexed chunks carry `01wb` audio blocks, the total
  count is even, and no chunk falls outside the observed
  `00dc` / `01wb` tag set. Per trace §4 every observed `.amv` file's
  `movi` payload follows this rigid 1:1 pairing rule —
  `comedian.amv` carries `1116 + 1116 = 2232` chunks,
  `noel-son-lumiere.amv` carries `2928 + 2928 = 5856` chunks, and
  the byte walk advances `8 + size` per chunk for the entire
  sequence under the rigid pattern. Failures report the first
  offending chunk position and the structural rule that was
  violated (audio-first first chunk, two consecutive videos / two
  consecutive audios, trailing unpaired video, or an out-of-set
  tag with the four tag bytes echoed). Useful for tooling that
  wants to confirm a recovered / extracted chunk sequence follows
  the device profile's strict pairing rule — for example, to flag
  a truncated file whose final video chunk has no following audio
  block, or a corrupted file with an unexpected non-`00dc`/`01wb`
  tag inside `movi`. Nine new unit tests cover the empty-slice
  accept, the smallest-valid-pair accept, the three-pair
  alternation accept, the audio-first reject naming `#0`, the
  consecutive-videos reject naming `#1`, the consecutive-audios
  reject naming `#2`, the trailing-unpaired-video reject naming
  the missing-trailing-audio condition, the `Other(_)` tag reject
  echoing the four tag bytes, and a worked-example
  `comedian.amv`-size 2232-chunk accept that mirrors the trace's
  end-to-end alternation count exactly. The demuxer's hot path
  does not invoke this check (it forwards chunks as packets per
  the container's no-decode contract); strictness is opt-in.

- `cargo-fuzz` harness under [`fuzz/`](./fuzz/) with two panic-free
  targets covering the parse + demuxer-open public surface.
  - `parse` exercises every public byte parser (`AmvHeader::parse`,
    `AmvWaveFormat::parse`, `ChunkHeader::parse`,
    `AmvAudioPreamble::parse`, `AmvDuration::from_packed` /
    `from_frame_count`) and every strict / cross-check helper
    (`AmvHeader::validate_sentinels`,
    `AmvWaveFormat::validate_sentinels`,
    `AmvWaveFormat::frame_interval_samples`,
    `AmvAudioPreamble::validate_sentinels`,
    `AmvAudioPreamble::is_consistent_with_frame_interval`,
    `AmvDuration::is_consistent_with_frame_count`) plus the §4a
    video-payload validators (`validate_video_payload_shape`,
    `validate_video_payload_no_internal_markers`) against
    arbitrary fuzz-supplied bytes.
  - `demuxer_open` drives the full `AmvDemuxer::open` + bounded
    `next_packet` drain path (capped at 32 packets per fuzz
    iteration) plus the strict-mode `AmvDemuxer::open_strict`
    variant, exercising the §1 RIFF probe, the §2 / §3 prelude
    walk, the §4 `movi` chunk loop, the §4c `AMV_END_` trailer
    detection, and the device-cut truncation-recovery surface
    against arbitrary attacker-controlled inputs.
  - The contract under test is that every entry point returns a
    typed `Result<…, AmvDemuxerError>` (or `oxideav_core::Result<…>`
    for the demuxer-open path) for any input byte sequence — no
    panic, no integer overflow in a debug build, no out-of-bounds
    index, no allocation proportional to an attacker-controlled
    `size` field in a chunk header. Both targets build clean on
    `nightly-aarch64-apple-darwin` via
    `cargo fuzz build {parse,demuxer_open}` and survive a 2 000
    mutated-iteration smoke run plus the staged `comedian.amv`
    device fixture as a seed input. The fuzz crate carries
    `default-features` on (matching the demuxer's open path) and
    pulls `libfuzzer-sys = "0.4"` alongside `oxideav-core = "0.1"`
    + the sibling `path = ".."` reference. The fuzz subdirectory
    is excluded from the parent crate's compilation via its own
    `[workspace] members = ["."]` declaration so the umbrella
    workspace does not pull it into normal `cargo build`.

- §4b ↔ §3b ↔ §2 frame-interval cross-check helpers — new
  `AmvWaveFormat::frame_interval_samples(fps) -> u32` typed accessor
  exposes the trace §4b worked-example sample budget per frame interval
  (`nSamplesPerSec ÷ fps`, integer truncation), reproducing the trace's
  recorded `22 050 ÷ 12 = 1837` mono-sample count for the comedian
  device profile's first audio block (and `22 050 ÷ 16 = 1378` for the
  noel profile). Companion
  `AmvAudioPreamble::is_consistent_with_frame_interval(samples_per_sec, fps)`
  cross-checks a parsed §4b preamble's `decoded_sample_count` against
  that derivation — `true` when the per-block sample count matches
  the integer-division budget exactly, `false` otherwise. Useful for
  tooling that wants to confirm a per-block sample count is consistent
  with the stream's frame-interval budget without re-implementing the
  §4b derivation — e.g. flagging a recovered truncated chunk whose
  preamble was clipped mid-write. Both helpers guard a zero `fps` so
  they stay infallible: `frame_interval_samples` short-circuits to
  `0`, and `is_consistent_with_frame_interval` only returns `true` on
  zero fps when the parsed sample count is also `0`. End-to-end test
  pins both helpers' arithmetic against each other across four fps
  values (12 / 16 / 24 / 30).

- §2 frame-count → packed-duration helpers — new
  `AmvDuration::from_frame_count(frame_count, fps)` constructor and
  companion `AmvDuration::is_consistent_with_frame_count(frame_count,
  fps)` cross-check, both surfaced on the existing public
  `AmvDuration` byte parser. `from_frame_count` applies the trace §2
  worked example as a pure function: `total_seconds = frame_count /
  fps`, then split into `[seconds, minutes, hours]` with each
  component saturating at `u8::MAX`. Reproduces `comedian.amv`'s
  device-written `0x0000_0121` (1116 chunks ÷ 12 fps → 1:33) exactly
  when round-tripped through `to_packed`. `is_consistent_with_frame_count`
  returns `true` when the receiver matches what `from_frame_count`
  would produce for the supplied `(frame_count, fps)` pair, and
  `false` on a mismatch — surfacing exactly the header-vs-chunk-count
  discrepancy a truncation-recovery pass needs to catch. Worked
  example: the comedian profile passes `(1116, 12)` and fails
  `(1115, 12)`; the noel profile fails `(2928, 16)` because the
  device-written header records the source clip's 3:02 duration
  (`0x0000_0302`) but the chunk count would integer-divide to 3:03
  (`0x0000_0303`). Both helpers guard a zero `fps` so they stay
  infallible without recreating the higher-level sentinel rejection.
  Nine new unit tests cover the comedian round-trip, the noel
  flooring behaviour, the hours-component roll-over, the
  zero-fps short-circuit, the `u8::MAX` hours saturation, the
  consistent-comedian accept, the noel-mismatch reject, the
  one-short-of-comedian reject, the zero-fps-only-matches-zero
  case, and the `from_frame_count`-then-`to_packed` round-trip for
  both fixtures' chunk counts. The muxer's `write_trailer`
  duration-patch path is refactored to delegate to
  `AmvDuration::from_frame_count`, so the worked-example arithmetic
  is recorded in exactly one place (the public byte-parser API) and
  the existing mux → demux round-trip test still patches in the
  expected `0x0000_0121` for the comedian fixture's 1116 frames at
  12 fps.

- §4a strict-marker video-payload sentinel — new
  `validate_video_payload_no_internal_markers` free function (also
  re-exported at the crate root) that walks the entropy window of a
  `00dc` chunk body between the SOI and EOI brackets and rejects any
  `FF xx` marker pair other than the byte-stuffing `FF 00` and the
  fill-byte `FF FF` variants. Per trace §4a the device-stripped
  bitstream carries **no** internal JPEG marker segments — no APP0
  (`FF E0`), no DQT (`FF DB`), no SOF0 (`FF C0`), no DHT (`FF C4`),
  no SOS (`FF DA`) — because the player splices its hardcoded quant /
  Huffman tables back in before decoding; the new helper is the
  strict counterpart of `validate_video_payload_shape` that confirms
  this invariant explicitly, reporting the offending marker byte and
  the byte position relative to the start of the chunk body when one
  is found. Eleven new unit tests cover the empty-entropy-window
  degenerate accept, the plain-entropy / byte-stuffed / fill-byte
  accepts, all five named-marker rejects (APP0 / DQT / SOF0 / DHT /
  SOS) with offset-position reporting, the premature-EOI reject, and
  the short-payload reject. A real-fixture
  `comedian_fixture_all_video_chunks_pass_no_internal_markers` test
  walks the staged `comedian.amv` end-to-end and asserts every one of
  the 1116 video chunks passes the new strict-marker scan, matching
  the trace's "first-frame marker scan found only SOI and EOI"
  observation across every frame in the fixture.
- §4a video-payload + §4b audio-preamble byte-shape sentinel validators
  — new `validate_video_payload_shape` free function plus
  `AmvAudioPreamble` byte-parser type with its own
  `validate_sentinels` helper. The video helper confirms the §4a
  invariants the trace records: the payload begins with `FF D8`
  (`JPEG_SOI`) at offset 0 and ends with `FF D9` (`JPEG_EOI`) at
  offset `size − 2`, naming the offending byte position when either
  invariant fails. The audio helper parses the 8-byte preamble into
  `(state, decoded_sample_count)` and gates strict validation on
  `decoded_sample_count > 0` — the one §4b cross-checkable
  invariant — while surfacing the `state` field verbatim because the
  trace records that value as per-block-varying and does not pin a
  constant. Public constants `JPEG_SOI`, `JPEG_EOI`, and
  `AMV_AUDIO_PREAMBLE_LEN` accompany the helpers so external tooling
  can reference the same byte tokens. Twelve new tests cover the
  comedian-shape SOI/EOI bracket, the 4-byte degenerate accept, the
  short-payload reject, the wrong-SOI / wrong-EOI rejections naming
  the byte position, the comedian first-block preamble shape, the
  noel first-block preamble shape, the zero-sample-count reject, and
  the "state field is not gated" invariant. A real-fixture
  `comedian_fixture_all_chunks_pass_payload_shape_sentinels` test
  walks the staged `comedian.amv` end-to-end and asserts every one
  of the 1116 video chunks passes the §4a SOI/EOI bracket check and
  every one of the 1116 audio chunks passes the §4b preamble check.
- `AmvDuration::to_packed` + `AmvDuration::total_seconds` — inverse
  round-trip helpers on the parsed `amvh +0x34` duration view.
  `to_packed` re-encodes the `[seconds, minutes, hours, 0]` little-
  endian layout the trace doc §2 records (the fourth byte is always
  written as `0` per the two observed device profiles), and
  `total_seconds` returns the duration as a whole-second `u32`
  (saturating-safe because the 8-bit-per-component packed layout
  caps the maximum duration well inside `u32::MAX`). Five new tests
  cover the comedian `0x0000_0121` and noel `0x0000_0302` round-trips,
  the always-zero +0x37 byte invariant, and the two `total_seconds`
  worked examples (1:33 = 93 s; 3:02 = 182 s).
- §3b audio `WAVEFORMATEX` device-profile sentinel validation — new
  `AmvWaveFormat::validate_sentinels` byte-parser helper plus
  integration into `AmvPrelude::parse_strict` /
  `AmvDemuxer::open_strict` so strict mode cross-checks the six fixed
  values the trace doc's §3b table records for the audio `strf` body:
  `wFormatTag == 1` (declared PCM at `+0x00`), `nChannels == 1`
  (mono at `+0x02`), `nAvgBytesPerSec == nSamplesPerSec * 2` (the
  decoded-PCM rate derivation at `+0x08`, matching the observed
  `44_100 == 22_050 * 2`), `nBlockAlign == 2` (16-bit block-align at
  `+0x0C`), `wBitsPerSample == 16` (decoded-PCM width at `+0x0E`), and
  `cbSize == 0` (WAVEFORMATEX extension marker at `+0x10`).
  `nSamplesPerSec` itself stays unvalidated — the trace records only
  the one observation (22 050 Hz) and does not document whether other
  Actions / ALi-chip device profiles also vary the audio sample rate.
  Eleven new tests cover acceptance of the comedian profile, a
  hypothetical 44 100 Hz cross-rate (validating the rate-free design),
  six per-constant rejections naming each `+0xNN` offset, two
  prelude-level integration rejections (non-PCM `wFormatTag` and
  inconsistent `nAvgBytesPerSec`), a demuxer-level
  `open_strict_rejects_wrong_audio_block_align` permissive-versus-strict
  divergence assertion, and an extended real-fixture cross-check
  confirming the staged `comedian.amv` device file satisfies every
  §3b invariant in addition to the previously-validated §2 / §3 set.
- §2 + §3 strict-mode sentinel validation — new `AmvDemuxer::open_strict`
  entrypoint plus `AmvHeader::validate_sentinels` byte-parser helper
  that cross-checks the trace doc's §2 (`amvh` body sentinel constants)
  and §3 (all-zero stream-header bodies) invariants the permissive
  parser silently accepts. §2 covers three relationships fixed by the
  doc table: `dwMicroSecPerFrame == 1_000_000 / fps` (the `+0x00 ÷
  +0x28` derivation that holds 83 333 / 12 in `comedian.amv` and
  62 500 / 16 in `noel-son-lumiere.amv`), `flag_one == 1` at the
  `+0x2C` constant, and `reserved_30 == 0` at `+0x30`. §3 covers the
  four "entirely zero" stream-header bodies the trace observes —
  56-byte video `strh`, 36-byte video `strf` (no `BITMAPINFOHEADER`),
  48-byte audio `strh` — and any non-zero byte in those regions
  surfaces an `InvalidData` error naming the offending file offset.
  The default `AmvDemuxer::open` entrypoint stays permissive so
  existing callers keep their relaxed acceptance; strictness is
  opt-in. Fifteen new unit tests cover the §2 sentinel triple under
  both the comedian (12 fps) and noel (16 fps) device profiles, four
  rejection shapes (zero fps, inconsistent micros_per_frame, wrong
  flag_one, non-zero reserved_30), a §3 video-strh non-zero rejection,
  a permissive-versus-strict divergence assertion against a corrupted
  `reserved_30` byte, three demuxer-level strict-open shapes (synthetic
  comedian accept, corrupted flag_one reject, non-zero video-strh
  reject), and a real-fixture cross-check confirming the staged
  `comedian.amv` device file satisfies every §2 + §3 invariant.
- §4c trailer-recovery — `AmvDemuxer` now drains gracefully when a
  `.amv` file is truncated short of the `AMV_END_` ASCII trailer
  (common in field-collected files from cheap portable players that
  lose power mid-write). Any short read at a chunk-header boundary,
  inside a chunk header, or inside a chunk body is treated as a
  graceful EOF — every complete chunk preceding the truncation is
  still emitted as a normal `Packet`, and the new
  `AmvDemuxer::is_truncated()` accessor returns `true` so callers
  can tell apart "drained 1116 / 1116 chunks via the trailer" from
  "drained 1043 / 1116 chunks then the device died". The flag stays
  `false` while the walker is still inside the payload and only flips
  on the truncation-driven EOF, never preemptively. `build_chunk_index`
  applies the same recovery: a truncated tail (missing trailer, partial
  chunk header, partial audio preamble) breaks the build cleanly
  instead of returning an error, and the resulting index covers every
  chunk that did fully land — so an indexed seek built post-truncation
  still navigates the surviving payload correctly. Ten new tests cover
  the complete-file baseline, missing-trailer, mid-chunk-header,
  mid-video-body, mid-audio-body, zero-bytes-after-last-chunk, the
  flag-doesn't-flip-mid-walk invariant, two index-build truncation
  patterns, and post-truncation indexed seek.
- `AmvDemuxer::build_chunk_index` + `AmvDemuxer::chunk_index` —
  lazy in-memory chunk-index cache. AMV files carry no embedded index
  (trace §1 quirk #2), so the build walks the `movi` payload once and
  records every chunk's file offset, kind, and pre-emit per-stream PTS
  values into a `Vec<ChunkIndexEntry>` (newly-exported public type).
  Once populated, `seek_to` switches from its disk-walking loop to a
  binary-search-style lookup over the cached entries — no more
  re-reading every chunk header per seek. The build is idempotent and
  preserves the walker's current cursor / PTS counters so it can be
  invoked mid-walk. Nine new unit tests cover index population,
  chunk-order parity, walker-state preservation, indexed-vs-linear
  seek parity across multiple PTS values, past-end clamping,
  idempotency, and a real-fixture indexed seek that confirms the
  recovered `comedian.amv` frame 500 still starts with the JPEG SOI
  bytes (`FF D8`).
- `AmvDemuxer::seek_to` — linear-walk seek over the `movi` payload.
  AMV carries no `idx1` / OpenDML index (trace §1 quirk #2), so the
  implementation rewinds to `movi_start` when the target PTS is behind
  the current cursor and walks forward otherwise. Chunk bodies are
  skipped via `Seek` so video JPEGs are never allocated on the seek
  path; the 8-byte §4b audio preamble is read inline to keep the
  running decoded-sample-count up to date. Every video chunk is intra
  (§4a) so the stream-0 landing is exact; stream-1 lands at the first
  chunk whose cumulative sample count reaches or exceeds the request.
  Six unit tests cover backwards-rewind, forward-walk, audio
  cumulative-PTS, past-end clamping, PTS-zero rewind, and argument
  validation; one real-fixture test (`comedian_fixture_seek_to_video_frame_500`)
  drains to EOF, rewinds to video frame 500, and confirms the recovered
  payload still starts with `FF D8` (JPEG SOI per §4a).
- `AmvMuxer` — byte-faithful inverse of `AmvDemuxer`. Writes a complete
  AMV container from a `[video, audio]` `StreamInfo` pair: the §1 zeroed
  RIFF / LIST sizes, the populated §2 `amvh` body (packed-byte duration
  patched in `write_trailer` from the observed video-frame count), the
  §3 all-zero stream-header bodies plus the 20-byte audio `WAVEFORMATEX`,
  the §4 no-byte-padding chunk walk (`00dc` / `01wb` tagged by
  `Packet::stream_index`), and the §4c `AMV_END_` ASCII trailer. The
  muxer is registered under name `amv` alongside the demuxer.
- Round-trip test suite — mux 3 (video, audio) pairs through `AmvMuxer`,
  parse the result through `AmvDemuxer`, recover byte-identical payloads;
  separately, mux 1116 frames at 12 fps and confirm the patched duration
  decodes to the §2 worked-example `1:33`. A second test pins the real
  boxed `AmvMuxer` output against the test-only `build_via_no_box_muxer`
  helper so both code paths emit identical bytes.

- Clean-room AMV container demuxer rebuilt against
  `docs/container/amv/amv-container-trace.md`, the workspace-staged
  byte-level reverse-engineering trace (no external library source
  consulted, no web access).
- Standalone byte parsers — `AmvHeader` (`amvh` body: `dwMicroSecPerFrame`,
  width, height, fps, byte-packed duration), `AmvDuration` (the
  `[seconds, minutes, hours, 0]` packed-byte unpacker), `AmvWaveFormat` (the
  audio `strf` `WAVEFORMATEX`), `ChunkHeader` + `ChunkKind` (leaf-chunk
  framing with the AMV no-padding rule).
- `AmvDemuxer` implementing `oxideav_core::Demuxer`. Parses the prelude up to
  the `movi` opener, exposes two streams (video `mjpeg` at `1/fps`, audio
  `adpcm_amv` at `1/samples_per_sec`), and walks `movi` chunk-by-chunk
  emitting one packet per `00dc` / `01wb` leaf. Terminates at the
  `AMV_END_` 8-byte ASCII trailer with `Error::Eof`.
- Audio packet PTS / duration derived from the 8-byte preamble's
  `decoded_sample_count` field (§4b) so downstream pipelines can advance
  the audio clock by exact decoded-sample counts.
- Probe + registry wiring — `oxideav_amv::probe` returns `100` on the
  `RIFF .... 'AMV '` 12-byte signature, and `register` installs the demuxer
  under name `amv` with the `.amv` extension hint.
- End-to-end fixture test against `docs/container/amv/fixtures/comedian.amv`
  (1116 video + 1116 audio chunks, 128 × 96 @ 12 fps, 1:33 packed duration,
  first video chunk size 1633 bytes).

### Changed

- Crate description updated to reflect the demuxer-only scope (was: codec
  scaffold).
- `Cargo.toml` no longer depends on `oxideav-mjpeg` — the container does
  not run the JPEG decoder itself; downstream consumers wire that in.

## [0.0.8] — 2026-05-18

### Erased

- Prior master history was force-erased on **2026-05-18** under
  Hat-3 cold enforcement of the workspace clean-room policy
  (`docs/IMPLEMENTOR_ROUND.md`).

### Reset

- Crate reduced to a minimal `oxideav_core::register!` stub. Every
  public API returns `Error::NotImplemented`.

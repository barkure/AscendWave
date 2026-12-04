#pragma once

// On-chip tiles stay a fixed size. The x span and the row count are chosen from
// the current pitch so a 4th-order stencil still runs when one full row does not fit.
struct AwRowSpan {
 int span;
 int rows;
 int xChunks;
};

__aicore__ inline int aw_span_rows(int span, int halo, int tile, int win) {
 if (span < 8) return 0;
 int byTile = tile / span;
 int byWin = win / span - halo;
 int rows = byTile < byWin ? byTile : byWin;
 if (rows < 1) return 0;
 if (rows * span > tile || (rows + halo) * span > win) return 0;
 return rows;
}

__aicore__ inline AwRowSpan aw_fit_row_span(int pitch, int radius, int tile, int win) {
 AwRowSpan none{0, 0, 0};
 if (pitch < 8 || radius < 1 || tile < 8 || win <= tile) return none;
 int halo = 2 * radius;
 if ((pitch & 7) == 0) {
  int rows = aw_span_rows(pitch, halo, tile, win);
  if (rows >= 1) return AwRowSpan{pitch, rows, 1};
 }
 int denom = win - tile;
 int rowsBal = (tile * halo + denom - 1) / denom;
 if (rowsBal < 1) rowsBal = 1;
 int span = tile / rowsBal;
 int spanWin = win / (rowsBal + halo);
 if (spanWin < span) span = spanWin;
 span &= ~7;
 if (span > pitch) span = pitch & ~7;
 int rows = aw_span_rows(span, halo, tile, win);
 if (rows < 1) {
  span = win / (1 + halo);
  if (span > tile) span = tile;
  span &= ~7;
  if (span > pitch) span = pitch & ~7;
  rows = aw_span_rows(span, halo, tile, win);
 }
 if (rows < 1 || span < 8) return none;
 return AwRowSpan{span, rows, (pitch + span - 1) / span};
}

struct AwSpanLoc {
 int x0;
 int width;
 int y;
 int rows;
 int z;
 int64_t shot;
 int64_t at;
 int64_t local;
};

__aicore__ inline AwSpanLoc aw_span_loc(int64_t task, int xChunks, int yChunks, int activeZ,
 int loZ, int loY, int hiY, int chunkRows, int span, int pitch, int ny, int64_t plane) {
 AwSpanLoc loc;
 int xChunk = static_cast<int>(task % xChunks);
 int64_t tmp = task / xChunks;
 int yChunk = static_cast<int>(tmp % yChunks);
 tmp /= yChunks;
 loc.z = loZ + static_cast<int>(tmp % activeZ);
 loc.shot = tmp / activeZ;
 loc.y = loY + yChunk * chunkRows;
 int yRoom = hiY - loc.y;
 loc.rows = yRoom < chunkRows ? yRoom : chunkRows;
 loc.x0 = xChunk * span;
 int xRoom = pitch - loc.x0;
 loc.width = xRoom < span ? xRoom : span;
 loc.local = (int64_t(loc.z) * ny + loc.y) * pitch;
 loc.at = loc.shot * plane + loc.local;
 return loc;
}

__aicore__ inline void aw_load_span(LocalTensor<float>& dst, GlobalTensor<float>& gm,
 int64_t pos, int rows, int width, int pitch) {
 if (width == pitch) {
  DataCopy(dst, gm[pos], rows * width);
  return;
 }
 DataCopyParams p(static_cast<uint16_t>(rows), static_cast<uint16_t>(width >> 3),
  static_cast<uint16_t>((pitch - width) >> 3), 0);
 DataCopy(dst, gm[pos], p);
}

__aicore__ inline void aw_store_span(GlobalTensor<float>& gm, LocalTensor<float>& src,
 int64_t pos, int rows, int width, int pitch) {
 if (width == pitch) {
  DataCopy(gm[pos], src, rows * width);
  return;
 }
 DataCopyParams p(static_cast<uint16_t>(rows), static_cast<uint16_t>(width >> 3),
  0, static_cast<uint16_t>((pitch - width) >> 3));
 DataCopy(gm[pos], src, p);
}

__aicore__ inline void aw_load_span_unaligned(LocalTensor<float>& dst, GlobalTensor<float>& gm,
 int64_t pos, int rows, int width, int pitch) {
 DataCopyExtParams ep{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(float)),
  static_cast<uint32_t>((pitch - width) * sizeof(float)), 0, 0};
 DataCopyPadExtParams<float> pad{false, 0, 0, 0.f};
 DataCopyPad(dst, gm[pos], ep, pad);
}

__aicore__ inline void aw_fint_load_bank(LocalTensor<float>& uWin, LocalTensor<float>* bank,
 GlobalTensor<float>& uGM, int64_t at, int rows, int x0, int width, int pitch, int stepZ) {
 aw_load_span(uWin, uGM, at - 2 * int64_t(pitch) + x0, rows + 4, width, pitch);
 aw_load_span(bank[0], uGM, at + stepZ + x0, rows, width, pitch);
 aw_load_span(bank[1], uGM, at - stepZ + x0, rows, width, pitch);
 aw_load_span(bank[2], uGM, at + 2 * stepZ + x0, rows, width, pitch);
 aw_load_span(bank[3], uGM, at - 2 * stepZ + x0, rows, width, pitch);
 aw_load_span_unaligned(bank[4], uGM, at + x0 + 1, rows, width, pitch);
 aw_load_span_unaligned(bank[5], uGM, at + x0 - 1, rows, width, pitch);
 aw_load_span_unaligned(bank[6], uGM, at + x0 + 2, rows, width, pitch);
 aw_load_span_unaligned(bank[7], uGM, at + x0 - 2, rows, width, pitch);
}

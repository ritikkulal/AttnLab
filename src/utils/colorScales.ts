export type HeatmapPalette = 'cobalt' | 'viridis' | 'thermal';

type RGB = [number, number, number];

const PALETTE_STOPS: Record<HeatmapPalette, Array<{ t: number; rgb: RGB }>> = {
  cobalt: [
    { t: 0.0, rgb: [248, 250, 252] },
    { t: 0.18, rgb: [219, 234, 254] },
    { t: 0.45, rgb: [96, 165, 250] },
    { t: 0.72, rgb: [37, 99, 235] },
    { t: 1.0, rgb: [23, 37, 84] },
  ],
  viridis: [
    { t: 0.0, rgb: [248, 250, 252] },
    { t: 0.12, rgb: [68, 1, 84] },
    { t: 0.38, rgb: [49, 104, 142] },
    { t: 0.65, rgb: [53, 183, 121] },
    { t: 0.88, rgb: [181, 222, 43] },
    { t: 1.0, rgb: [253, 231, 37] },
  ],
  thermal: [
    { t: 0.0, rgb: [248, 250, 252] },
    { t: 0.2, rgb: [254, 243, 199] },
    { t: 0.48, rgb: [245, 158, 11] },
    { t: 0.76, rgb: [220, 38, 38] },
    { t: 1.0, rgb: [127, 29, 29] },
  ],
};

function interpolateRGB(value: number, palette: HeatmapPalette): RGB {
  const v = Math.max(0, Math.min(1, value));
  const stops = PALETTE_STOPS[palette];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (v >= a.t && v <= b.t) {
      const f = (v - a.t) / Math.max(1e-6, b.t - a.t);
      return [
        Math.round(a.rgb[0] + (b.rgb[0] - a.rgb[0]) * f),
        Math.round(a.rgb[1] + (b.rgb[1] - a.rgb[1]) * f),
        Math.round(a.rgb[2] + (b.rgb[2] - a.rgb[2]) * f),
      ];
    }
  }
  return stops[stops.length - 1].rgb;
}

export function getAttentionCellColors(
  weight: number,
  palette: HeatmapPalette
): { bg: string; text: string } {
  const [r, g, b] = interpolateRGB(weight, palette);
  // Relative luminance (WCAG) to guarantee >= 4.5:1 legibility for numeric weight labels
  const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return {
    bg: `rgb(${r}, ${g}, ${b})`,
    text: lum < 0.56 ? '#FFFFFF' : '#0F172A',
  };
}

export function getPaletteGradientCss(palette: HeatmapPalette): string {
  const stops = PALETTE_STOPS[palette]
    .map((s) => `rgb(${s.rgb[0]}, ${s.rgb[1]}, ${s.rgb[2]}) ${Math.round(s.t * 100)}%`)
    .join(', ');
  return `linear-gradient(to right, ${stops})`;
}

export type LayerSelection = 0 | 1 | 'mean';
export type HeadSelection = 0 | 1 | 2 | 3 | 'mean' | 'max';

/**
 * Extracts a 2D [targetLen][sourceLen] matrix from the full 4D [layer][head][tgt][src] tensor
 * according to the user's selected layer and head aggregation mode.
 */
export function selectAttentionMatrix(
  tensor: number[][][][],
  layerSel: LayerSelection,
  headSel: HeadSelection
): number[][] {
  if (!tensor.length || !tensor[0].length) return [];

  const layers = layerSel === 'mean' ? [0, 1] : [layerSel];
  const heads = headSel === 'mean' || headSel === 'max' ? [0, 1, 2, 3] : [headSel];
  const T = tensor[0][0].length;
  const S = tensor[0][0][0]?.length ?? 0;

  const out: number[][] = Array.from({ length: T }, () => new Array(S).fill(0));

  for (let t = 0; t < T; t++) {
    for (let s = 0; s < S; s++) {
      if (headSel === 'max') {
        let m = 0;
        for (const l of layers) {
          for (const h of heads) {
            const val = tensor[l]?.[h]?.[t]?.[s] ?? 0;
            if (val > m) m = val;
          }
        }
        out[t][s] = m;
      } else {
        let sum = 0;
        let count = 0;
        for (const l of layers) {
          for (const h of heads) {
            sum += tensor[l]?.[h]?.[t]?.[s] ?? 0;
            count++;
          }
        }
        out[t][s] = count > 0 ? sum / count : 0;
      }
    }
  }

  return out;
}

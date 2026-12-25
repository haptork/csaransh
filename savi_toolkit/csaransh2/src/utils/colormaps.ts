/** Perceptually ordered colormaps (stops sampled from viridis, plasma, magma, coolwarm). */
export const COLORMAPS: Record<string, string[]> = {
    viridis: ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725'],
    plasma: ['#0d0887', '#5c01a6', '#9c179e', '#cc4678', '#ed7953', '#fdb42f', '#f0f921'],
    magma: ['#000004', '#3b0f70', '#8c2981', '#de4968', '#fe9f6d', '#fcfdbf'],
    coolwarm: ['#3b4cc0', '#8db0fe', '#dddcdc', '#f49a7b', '#b40426'],
};

const parsed: Record<string, Array<[number, number, number]>> = {};
function stops(name: string): Array<[number, number, number]> {
    return parsed[name] ??= (COLORMAPS[name] ?? COLORMAPS.viridis).map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255) as [number, number, number]);
}

/** Color for t in [0,1] as linear 0..1 RGB. */
export function sampleColormap(name: string, t: number): [number, number, number] {
    const s = stops(name);
    const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (s.length - 1);
    const i = Math.min(s.length - 2, Math.floor(x)), f = x - i;
    return [0, 1, 2].map(k => s[i][k] + (s[i + 1][k] - s[i][k]) * f) as [number, number, number];
}

export function colormapCss(name: string): string {
    return `linear-gradient(90deg, ${(COLORMAPS[name] ?? COLORMAPS.viridis).join(', ')})`;
}

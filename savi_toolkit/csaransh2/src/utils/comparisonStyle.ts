/** Display-only method styling. Families keep their established hue. */
export function comparisonShade(hex: string): string {
    const parts = hex.replace('#', '').match(/../g);
    if (!parts || parts.length !== 3) return hex;
    return '#' + parts.map(v => Math.round(parseInt(v, 16) * .76 + 255 * .24).toString(16).padStart(2, '0')).join('');
}

/** WCAG contrast ratio of two '#rrggbb' colours. */
export function contrastRatio(a: string, b: string): number {
    const lum = (hex: string) => (hex.replace('#', '').match(/../g) ?? ['0', '0', '0']).map(v => parseInt(v, 16) / 255)
        .map(v => v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4).reduce((n, v, i) => n + v * [0.2126, 0.7152, 0.0722][i], 0);
    const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
    return (x + 0.05) / (y + 0.05);
}
/** The status bar's lightest backing: its panel colour, 90 % opaque over the white viewer page. */
export const STATUS_BAR_BACKING = '#2c2c30';
/** A family colour shaded toward white, keeping its hue, until it reads at 4.5:1 on the status bar. */
export function readableOnBar(hex: string): string {
    let colour = hex;
    for (let i = 0; i < 8 && /^#[0-9a-f]{6}$/i.test(colour) && contrastRatio(colour, STATUS_BAR_BACKING) < 4.5; i++) colour = comparisonShade(colour);
    return colour;
}

/** Arc-length intervals on the rendered curve; never changes saved coordinates. */
export function comparisonDashes(length: number): [number, number][] {
    if (!Number.isFinite(length) || length <= 0) return [];
    const result: [number, number][] = [];
    for (let start = 0; start < length; start += 3.6) result.push([start / length, Math.min(start + 2.4, length) / length]);
    return result;
}

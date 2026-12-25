/** Select a resolved FCC perfect family; never infer it from an orientation hue. */
export function isFccPerfectFamily(family?: string): boolean {
    return (family ?? '').replace(/½/g, '1/2').replace(/⟨/g, '<').replace(/⟩/g, '>').replace(/\s+/g, '') === '1/2<110>';
}

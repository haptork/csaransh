import type { CascadeVizData } from '../types';

export function shouldPreserveFrameView(previous: CascadeVizData | null, next: CascadeVizData): boolean {
    if (!previous || previous.structure !== next.structure) return false;
    if (!previous.benchmark && !next.benchmark) return true;
    return Boolean(previous.benchmark?.case && previous.benchmark.case === next.benchmark?.case);
}

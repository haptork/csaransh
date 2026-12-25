import './styles.css';

const icon = (paths: string) => `<svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor" aria-hidden="true">${paths}</svg>`;
const previousIcon = icon('<path d="M5 5h2v14H5zM19 5v14L8 12z"/>');
const nextIcon = icon('<path d="M17 5h2v14h-2zM5 5l11 7-11 7z"/>');
const playIcon = icon('<path d="M7 4l13 8-13 8z"/>');
const pauseIcon = icon('<path d="M6 4h4v16H6zM14 4h4v16h-4z"/>');

/**
 * Frame navigation component for multi-frame cascade data
 */
export class FrameNavigator {
    private navGroup: HTMLElement;
    private currentFrame: number = 0;
    private totalFrames: number = 0;
    private frameInput!: HTMLInputElement;
    private onIndexChange: (index: number) => Promise<void>;
    private playButton!: HTMLButtonElement;
    private speedSelect!: HTMLSelectElement;
    private seekBar!: HTMLInputElement;
    private seekTimer?: ReturnType<typeof setTimeout>;
    private playing = false;
    private playbackGeneration = 0;

    constructor(container: HTMLElement, onIndexChange: (index: number) => Promise<void>) {
        this.onIndexChange = onIndexChange;
        this.navGroup = this.createNavigator();
        container.appendChild(this.navGroup);
        const stats = container.querySelector('.stats-panel');
        if (stats) {
            const observer = new ResizeObserver(() => {
                this.navGroup.style.bottom = `${stats.getBoundingClientRect().height + 12}px`;
            });
            observer.observe(stats);
        }
        this.hide(); // Hidden by default until data is loaded
    }

    private createNavigator(): HTMLElement {
        const nav = document.createElement('div');
        nav.id = 'frame-navigator';
        nav.className = 'frame-navigator';

        // Previous button
        const prevBtn = document.createElement('button');
        prevBtn.className = 'frame-nav-btn';
        prevBtn.innerHTML = previousIcon;
        prevBtn.title = 'Previous frame';
        prevBtn.setAttribute('aria-label', 'Previous frame');
        prevBtn.addEventListener('click', () => this.goToPrevious());

        // Frame counter input
        this.frameInput = document.createElement('input');
        this.frameInput.type = 'number';
        this.frameInput.className = 'frame-input';
        this.frameInput.min = '0';
        this.frameInput.value = '0';
        this.frameInput.setAttribute('aria-label', 'Frame number');
        this.frameInput.addEventListener('change', () => this.onFrameInputChange());
        this.frameInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                this.onFrameInputChange();
            }
        });

        // Total frames label
        const totalLabel = document.createElement('span');
        totalLabel.className = 'frame-total';
        totalLabel.textContent = '/ 0';

        // Next button
        const nextBtn = document.createElement('button');
        nextBtn.className = 'frame-nav-btn';
        nextBtn.classList.add('frame-next');
        nextBtn.innerHTML = nextIcon;
        nextBtn.title = 'Next frame';
        nextBtn.setAttribute('aria-label', 'Next frame');
        nextBtn.addEventListener('click', () => this.goToNext());

        this.playButton = document.createElement('button');
        this.playButton.className = 'frame-nav-btn';
        this.playButton.innerHTML = playIcon;
        this.playButton.title = 'Play frames (loops at the end)';
        this.playButton.setAttribute('aria-label', 'Play frames');
        this.playButton.addEventListener('click', () => {
            if (this.playing) this.stopPlayback();
            else void this.play();
        });

        this.speedSelect = document.createElement('select');
        this.speedSelect.className = 'frame-speed';
        this.speedSelect.id = 'playback-speed';
        this.speedSelect.title = 'Playback speed';
        this.speedSelect.setAttribute('aria-label', 'Playback speed');
        for (const multiplier of [0.25, 0.5, 1, 2, 4, 6]) {
            const option = document.createElement('option');
            option.value = String(multiplier * 5);
            option.textContent = `${multiplier}×`;
            this.speedSelect.appendChild(option);
        }
        this.speedSelect.value = '5';

        const transport = document.createElement('div');
        transport.className = 'frame-transport';
        transport.append(prevBtn, this.playButton, nextBtn);

        this.seekBar = document.createElement('input');
        this.seekBar.type = 'range';
        this.seekBar.className = 'frame-seek';
        this.seekBar.min = '0';
        this.seekBar.max = '0';
        this.seekBar.step = '1';
        this.seekBar.value = '0';
        this.seekBar.setAttribute('aria-label', 'Seek to frame');
        this.seekBar.addEventListener('input', () => {
            this.stopPlayback();
            const index = Number(this.seekBar.value);
            this.currentFrame = index;
            this.updateUI();
            clearTimeout(this.seekTimer);
            this.seekTimer = setTimeout(() => void this.goToFrame(index), 60);
        });
        this.seekBar.addEventListener('change', () => {
            clearTimeout(this.seekTimer);
            void this.goToFrame(Number(this.seekBar.value));
        });

        const counter = document.createElement('div');
        counter.className = 'frame-counter';
        const frameLabel = document.createElement('span');
        frameLabel.textContent = 'Frame';
        counter.append(frameLabel, this.frameInput, totalLabel);

        const speed = document.createElement('label');
        speed.className = 'frame-speed-label';
        speed.htmlFor = this.speedSelect.id;
        speed.append('Speed', this.speedSelect);
        nav.append(transport, this.seekBar, counter, speed);

        return nav;
    }

    /**
     * Set total frames and visibility
     */
    setFrameCount(total: number): void {
        this.stopPlayback();
        clearTimeout(this.seekTimer);
        this.totalFrames = total;
        this.currentFrame = 0;
        
        // Only show navigator if we have multiple frames
        if (this.totalFrames > 1) {
            this.show();
        } else {
            this.hide();
        }
        this.updateUI();
    }

    /**
     * Navigate to specific frame
     */
    async goToFrame(frameIndex: number): Promise<void> {
        if (frameIndex < 0 || frameIndex >= this.totalFrames) {
            return;
        }

        this.currentFrame = frameIndex;
        this.updateUI();
        await this.onIndexChange(this.currentFrame);
    }

    private goToPrevious(): void {
        if (this.currentFrame > 0) {
            this.goToFrame(this.currentFrame - 1);
        }
    }

    private goToNext(): void {
        if (this.currentFrame < this.totalFrames - 1) {
            this.goToFrame(this.currentFrame + 1);
        }
    }

    private onFrameInputChange(): void {
        const value = parseInt(this.frameInput.value, 10);
        if (!isNaN(value)) {
            this.goToFrame(value);
        } else {
            // Reset to current frame if invalid
            this.frameInput.value = this.currentFrame.toString();
        }
    }

    private updateUI(): void {
        this.frameInput.value = this.currentFrame.toString();
        this.frameInput.max = (this.totalFrames - 1).toString();
        this.seekBar.max = String(Math.max(0, this.totalFrames - 1));
        this.seekBar.value = String(this.currentFrame);
        this.seekBar.setAttribute('aria-valuetext', `Frame ${this.currentFrame} of ${Math.max(0, this.totalFrames - 1)}`);

        const totalLabel = this.navGroup.querySelector('.frame-total') as HTMLElement;
        if (totalLabel) {
            totalLabel.textContent = `/ ${this.totalFrames - 1}`;
        }

        // Disable buttons at boundaries
        const prevBtn = this.navGroup.querySelector('.frame-nav-btn:first-child') as HTMLButtonElement;
        const nextBtn = this.navGroup.querySelector('.frame-next') as HTMLButtonElement;

        if (prevBtn) prevBtn.disabled = this.currentFrame === 0;
        if (nextBtn) nextBtn.disabled = this.currentFrame === this.totalFrames - 1;
    }

    private async play(): Promise<void> {
        if (this.totalFrames < 2) return;
        this.playing = true;
        const generation = ++this.playbackGeneration;
        this.playButton.innerHTML = pauseIcon;
        this.playButton.title = 'Pause playback';
        this.playButton.setAttribute('aria-label', 'Pause playback');
        while (this.playing && generation === this.playbackGeneration) {
            await new Promise(resolve => setTimeout(resolve, 1000 / Number(this.speedSelect.value)));
            if (!this.playing || generation !== this.playbackGeneration) break;
            await this.goToFrame((this.currentFrame + 1) % this.totalFrames);
        }
    }

    private stopPlayback(): void {
        this.playing = false;
        this.playbackGeneration++;
        this.playButton.innerHTML = playIcon;
        this.playButton.title = 'Play frames (loops at the end)';
        this.playButton.setAttribute('aria-label', 'Play frames');
    }

    private show(): void {
        this.navGroup.style.display = 'flex';
    }

    private hide(): void {
        this.navGroup.style.display = 'none';
    }

    /**
     * Get current frame index
     */
    getCurrentFrame(): number {
        return this.currentFrame;
    }

    /**
     * Get total number of frames
     */
    getTotalFrames(): number {
        return this.totalFrames;
    }
}

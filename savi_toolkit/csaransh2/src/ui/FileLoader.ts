import './styles.css';

/**
 * JSON file loader component
 */
export class FileLoader {
    private loadBtn: HTMLElement;
    private loadFolderBtn: HTMLElement;
    private fileInput: HTMLInputElement;
    private folderInput: HTMLInputElement;
    private onLoad: (data: any | any[], sourceName?: string, fileMap?: Map<string, File>) => void;

    constructor(container: HTMLElement, onLoad: (data: any | any[], sourceName?: string, fileMap?: Map<string, File>) => void) {
        this.onLoad = onLoad;
        this.fileInput = this.createFileInput();
        this.folderInput = this.createFolderInput();
        
        const btnGroup = document.createElement('div');
        btnGroup.className = 'file-loader-group';
        
        this.loadBtn = this.createLoadButton();
        this.loadFolderBtn = this.createLoadFolderButton();
        
        btnGroup.appendChild(this.fileInput);
        btnGroup.appendChild(this.folderInput);
        btnGroup.appendChild(this.loadBtn);
        btnGroup.appendChild(this.loadFolderBtn);
        
        container.appendChild(btnGroup);
    }

    private createFileInput(): HTMLInputElement {
        const input = document.createElement('input');
        input.type = 'file';
        input.id = 'json-file-input';
        input.accept = '.json';
        input.style.display = 'none';
        input.addEventListener('change', (e) => this.handleFileSelect(e));
        return input;
    }

    private createFolderInput(): HTMLInputElement {
        const input = document.createElement('input');
        input.type = 'file';
        input.id = 'json-folder-input';
        // @ts-ignore - webkitdirectory is standard in browsers but not TS
        input.webkitdirectory = true;
        // @ts-ignore
        input.directory = true;
        input.style.display = 'none';
        input.addEventListener('change', (e) => this.handleFolderSelect(e));
        return input;
    }

    private createLoadButton(): HTMLElement {
        const btn = document.createElement('button');
        btn.className = 'legend-info-btn';
        // File Icon
        btn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <path d="M13 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"></path>
      <polyline points="13 2 13 9 20 9"></polyline>
    </svg>`;
        btn.title = 'Load single file';
        btn.addEventListener('click', () => this.fileInput.click());
        return btn;
    }

    private createLoadFolderButton(): HTMLElement {
        const btn = document.createElement('button');
        btn.className = 'legend-info-btn';
        // Folder Icon
        btn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path>
    </svg>`;
        btn.title = 'Load split cascade folder';
        btn.addEventListener('click', () => this.folderInput.click());
        return btn;
    }

    private async handleFileSelect(event: Event): Promise<void> {
        const input = event.target as HTMLInputElement;
        const file = input.files?.[0];
        if (!file) return;

        try {
            const text = await file.text();
            const data = JSON.parse(text);

            // Check if data is an array (multi-frame)
            if (Array.isArray(data)) {
                if (data.length === 0) {
                    this.showNotification('Error: Empty data array', 'error');
                    return;
                }
                console.log(`Loaded ${data.length} frames`);
                this.showNotification(`Loaded: ${file.name} (${data.length} frames)`, 'success');
            } else {
                this.showNotification(`Loaded: ${file.name}`, 'success');
            }

            // Pass data as-is (array or single object)
            this.onLoad(data, file.name);
        } catch (error) {
            this.showNotification(`Failed to load: ${error}`, 'error');
        }

        // Reset input for re-selecting same file
        input.value = '';
    }

    private async handleFolderSelect(event: Event): Promise<void> {
        const input = event.target as HTMLInputElement;
        const files = input.files;
        if (!files || files.length === 0) return;

        // 1. Find manifest.json
        let manifestFile: File | null = null;
        const fileMap = new Map<string, File>();

        for (let i = 0; i < files.length; i++) {
            const file = files[i];
            if (file.name === 'manifest.json') {
                manifestFile = file;
            }
            fileMap.set(file.name, file);
        }

        if (!manifestFile) {
            this.showNotification('Error: No manifest.json found in folder', 'error');
            return;
        }

        try {
            const text = await manifestFile.text();
            const data = JSON.parse(text);
            
            if (!data.isManifest) {
                this.showNotification('Error: manifest.json is invalid', 'error');
                return;
            }

            this.showNotification(`Loaded Manifest: ${data.items.length} items`, 'success');
            this.onLoad(data, manifestFile.name, fileMap);

        } catch (error) {
            this.showNotification(`Failed to parse manifest: ${error}`, 'error');
        }
        
        input.value = '';
    }

    private showNotification(message: string, type: 'success' | 'error'): void {
        const existing = document.querySelector('.file-notification');
        if (existing) existing.remove();

        const notification = document.createElement('div');
        notification.className = `file-notification ${type}`;
        notification.textContent = message;
        document.body.appendChild(notification);

        setTimeout(() => notification.remove(), 3000);
    }
}

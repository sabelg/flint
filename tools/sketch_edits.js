// Scene documents use authored object IDs. Runtime handles are local to a build.
class FlintSceneEdits {
    constructor(scene, ids, validate) {
        this.scene = scene;
        this.ids = new Set(ids);
        this.validate = validate;
        this.storageKey = "flint.scene-edits.v1." + scene;
        this.values = new Map();
        this.past = [];
        this.future = [];
        this.saved = false;
        try {
            const saved = localStorage.getItem(this.storageKey);
            if (saved) {
                this.values = this.decode(saved, true);
                this.saved = true;
            }
        } catch { /* Storage may be unavailable for an offline page. */ }
    }

    decode(contents, recovering = false) {
        const document = JSON.parse(contents);
        if (!document || document.format !== "flint.scene-edits" || document.version !== 1)
            throw new Error("Choose a Flint scene edits file (version 1).");
        if (document.scene !== this.scene)
            throw new Error("These edits belong to a different scene.");
        if (!document.overrides || Array.isArray(document.overrides) || typeof document.overrides !== "object")
            throw new Error("The file is missing object overrides.");
        const values = new Map(Object.entries(document.overrides));
        for (const [id, value] of values) {
            if (recovering && !this.ids.has(id)) {
                values.delete(id);
                continue;
            }
            if (!this.ids.has(id) || !this.validate(value, id))
                throw new Error("Unrecognized object or invalid edit: " + id);
        }
        return values;
    }

    serialize() {
        return JSON.stringify({format: "flint.scene-edits", version: 1, scene: this.scene,
            overrides: Object.fromEntries([...this.values].sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0))}, null, 2);
    }

    save() {
        try {
            localStorage.setItem(this.storageKey, this.serialize());
            this.saved = true;
        } catch { this.saved = false; }
    }

    replace(next) {
        this.past.push(this.values);
        if (this.past.length > 80) this.past.shift();
        this.future = [];
        this.values = next;
        this.save();
    }

    change(id, value) {
        if (!this.ids.has(id) || (value !== null && !this.validate(value, id)))
            throw new Error("This edit is outside the supported range.");
        const next = new Map(this.values);
        if (value === null) next.delete(id);
        else next.set(id, {...value});
        this.replace(next);
    }

    undo() {
        if (!this.past.length) return;
        this.future.push(this.values);
        this.values = this.past.pop();
        this.save();
    }

    redo() {
        if (!this.future.length) return;
        this.past.push(this.values);
        this.values = this.future.pop();
        this.save();
    }

    bindFiles(download, upload, notice, refresh, {
        serialize = () => this.serialize(),
        restore = contents => { this.replace(this.decode(contents)); return this.saved; }
    } = {}) {
        download.onclick = () => {
            const url = URL.createObjectURL(new Blob([serialize()], {type: "application/json"}));
            const link = document.createElement("a");
            link.href = url;
            link.download = this.scene + ".edits.json";
            link.click();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        };
        upload.onchange = async () => {
            const file = upload.files[0];
            upload.value = "";
            if (!file) return;
            try {
                if (file.size > 2 * 1024 * 1024) throw new Error("Choose a file under 2 MiB.");
                const saved = restore(await file.text());
                refresh();
                notice.textContent = saved ? "Imported and saved on this device." : "Imported for this visit.";
            } catch (error) { notice.textContent = error.message; }
        };
    }

    // Compose a world-space yaw, uniform scale and displacement at the authored origin.
    // Preserve the existing basis, including transforms inherited from parent nodes.
    static transform(matrix, yaw, scale, displacement) {
        const out = new Float32Array(matrix);
        const c = Math.cos(yaw) * scale, s = Math.sin(yaw) * scale;
        for (const i of [0, 4, 8]) {
            out[i] = c * matrix[i] + s * matrix[i+2];
            out[i+1] = scale * matrix[i+1];
            out[i+2] = c * matrix[i+2] - s * matrix[i];
        }
        for (let i = 0; i < 3; i++) out[12+i] += displacement[i];
        return out;
    }
}

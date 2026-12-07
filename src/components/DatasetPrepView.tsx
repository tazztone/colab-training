import React, { useRef, useState } from 'react';
import {
  Upload,
  CheckCircle2,
  AlertTriangle,
  Eye,
  EyeOff,
  RotateCcw,
  Download,
  Wand2,
} from 'lucide-react';
import {
  CAPTION_SYSTEM_PROMPT,
  DatasetItem,
  SAMPLE_DATASET_ITEMS,
  isMaskFlagged,
  normalizeCaption,
} from '../lib/datasetPrep';

interface DatasetPrepViewProps {
  triggerWord: string;
  onSyncImageCount: (count: number) => void;
}

export const DatasetPrepView: React.FC<DatasetPrepViewProps> = ({
  triggerWord,
  onSyncImageCount,
}) => {
  const [items, setItems] = useState<DatasetItem[]>(SAMPLE_DATASET_ITEMS);
  const [minShortSide, setMinShortSide] = useState(512);
  const [allowSmall, setAllowSmall] = useState(false);
  const [showMaskOverlay, setShowMaskOverlay] = useState(true);
  const [filterMode, setFilterMode] = useState<'all' | 'flagged' | 'missing_trigger'>('all');
  const [selectedId, setSelectedId] = useState<string>(SAMPLE_DATASET_ITEMS[0].id);
  const [showPromptRef, setShowPromptRef] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const keptItems = items.filter((item) => !item.skippedSmall || allowSmall);
  const skippedSmallCount = items.filter((item) => item.skippedSmall && !allowSmall).length;
  const flaggedMasksCount = keptItems.filter(
    (item) => item.maskIncluded && isMaskFlagged(item.fgRatio)
  ).length;
  const missingTriggerCount = keptItems.filter(
    (item) => !item.caption.includes('[trigger]')
  ).length;

  const visibleItems = items.filter((item) => {
    if (filterMode === 'flagged') {
      return isMaskFlagged(item.fgRatio);
    }
    if (filterMode === 'missing_trigger') {
      return !item.caption.includes('[trigger]');
    }
    return true;
  });

  const activeItem = items.find((i) => i.id === selectedId) ?? items[0];

  const handleFilesSelected = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;

    const files = Array.from(fileList);
    const txtMap = new Map<string, string>();
    for (const f of files) {
      if (f.name.toLowerCase().endsWith('.txt')) {
        const stem = f.name.replace(/\.txt$/i, '');
        txtMap.set(stem, (await f.text()).trim());
      }
    }

    const imageFiles = files.filter((f) => /\.(jpe?g|png|webp)$/i.test(f.name));
    if (imageFiles.length === 0) return;

    const usedStems = new Set(items.map((i) => i.sanitizedStem));
    const added: DatasetItem[] = [];

    for (const file of imageFiles) {
      const url = URL.createObjectURL(file);
      const dims = await new Promise<{ w: number; h: number }>((resolve) => {
        const img = new Image();
        img.onload = () => resolve({ w: img.naturalWidth, h: img.naturalHeight });
        img.onerror = () => resolve({ w: 0, h: 0 });
        img.src = url;
      });

      const rawStem = file.name.replace(/\.[^.]+$/, '');
      let stem = rawStem;
      let idx = 1;
      while (usedStems.has(stem)) {
        stem = `${rawStem}_${idx}`;
        idx += 1;
      }
      usedStems.add(stem);

      const ext = /\.(jpe?g)$/i.test(file.name) ? '.jpg' : '.png';
      const shortSide = Math.min(dims.w, dims.h);
      const sidecar = txtMap.get(rawStem) ?? '';

      added.push({
        id: `upload-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        originalName: file.name,
        sanitizedStem: stem,
        ext,
        width: dims.w,
        height: dims.h,
        skippedSmall: shortSide < minShortSide,
        previewUrl: url,
        caption: sidecar || `[trigger], natural photograph (${stem.replace(/_/g, ' ')})`,
        fgRatio: 0.42,
        maskIncluded: true,
      });
    }

    const nextItems = [...items, ...added];
    setItems(nextItems);
    setSelectedId(added[0].id);
    onSyncImageCount(nextItems.filter((i) => !i.skippedSmall || allowSmall).length);
  };

  const handleNormalizeAll = () => {
    setItems((prev) =>
      prev.map((item) => ({
        ...item,
        caption: normalizeCaption(item.caption),
      }))
    );
  };

  const handleUpdateItem = (id: string, patch: Partial<DatasetItem>) => {
    setItems((prev) => prev.map((item) => (item.id === id ? { ...item, ...patch } : item)));
  };

  const handleExportManifest = () => {
    const payload = {
      min_short_side: minShortSide,
      allow_small: allowSmall,
      kept_images: keptItems.length,
      skipped_small: items
        .filter((i) => i.skippedSmall && !allowSmall)
        .map((i) => `${i.originalName} (${i.width}x${i.height})`),
      flagged_masks: keptItems
        .filter((i) => i.maskIncluded && isMaskFlagged(i.fgRatio))
        .map((i) => ({ image: `${i.sanitizedStem}${i.ext}`, fg_ratio: Number(i.fgRatio.toFixed(3)) })),
      captions: keptItems.map((i) => ({
        file: `${i.sanitizedStem}.txt`,
        caption: i.caption,
        mask_enabled: i.maskIncluded,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'dataset_qa_manifest.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8">
      <section className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
        <div className="max-w-2xl">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            prep_dataset.py · EXIF Sanitization · OpenRouter VLM Captions · BiRefNet Mask QA
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100 sm:text-3xl [text-wrap:balance]">
            Dataset Prep &amp; Mask Contact Sheet QA
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            Inspect captions for the <code className="text-xs text-slate-800 dark:text-slate-200">[trigger]</code> placeholder (mapped to{' '}
            <code className="text-xs text-slate-800 dark:text-slate-200">{triggerWord}</code> at training time), verify short-side resolution,
            and review BiRefNet mask coverage before staging on Colab NVMe.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".jpg,.jpeg,.png,.webp,.txt"
            onChange={(e) => handleFilesSelected(e.target.files)}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white dark:text-slate-950 bg-slate-900 dark:bg-slate-100 rounded-md hover:bg-slate-800 dark:hover:bg-white transition-colors whitespace-nowrap shrink-0"
          >
            <Upload className="w-3.5 h-3.5" />
            Add Local Images / .txt
          </button>
          <button
            type="button"
            onClick={handleNormalizeAll}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            <Wand2 className="w-3.5 h-3.5" />
            Normalize Captions
          </button>
          <button
            type="button"
            onClick={handleExportManifest}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Export QA JSON
          </button>
        </div>
      </section>

      {/* Summary Strip */}
      <section className="grid grid-cols-2 gap-4 md:grid-cols-4 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5">
        <div>
          <p className="text-xs text-slate-500 dark:text-slate-400">Kept Images</p>
          <p className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900 dark:text-slate-100">
            {keptItems.length}
          </p>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Target 20–45 images · min {minShortSide}px
          </p>
        </div>
        <div>
          <p className="text-xs text-slate-500 dark:text-slate-400">Skipped (&lt;{minShortSide}px)</p>
          <p className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900 dark:text-slate-100">
            {skippedSmallCount}
          </p>
          <label className="mt-1 inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400 cursor-pointer">
            <input
              type="checkbox"
              checked={allowSmall}
              onChange={(e) => setAllowSmall(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 dark:border-slate-600 accent-slate-900 dark:accent-slate-200"
            />
            Allow small images
          </label>
        </div>
        <div>
          <p className="text-xs text-slate-500 dark:text-slate-400">Flagged Masks (&lt;15% / &gt;85%)</p>
          <p
            className={`mt-1 text-2xl font-semibold font-mono tabular-nums ${
              flaggedMasksCount > 0 ? 'text-amber-700 dark:text-amber-400' : 'text-emerald-700 dark:text-emerald-400'
            }`}
          >
            {flaggedMasksCount}
          </p>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            {flaggedMasksCount > 0 ? 'Review or drop before run' : 'All active masks nominal'}
          </p>
        </div>
        <div>
          <p className="text-xs text-slate-500 dark:text-slate-400">Missing [trigger]</p>
          <p
            className={`mt-1 text-2xl font-semibold font-mono tabular-nums ${
              missingTriggerCount > 0 ? 'text-red-600 dark:text-red-400' : 'text-emerald-700 dark:text-emerald-400'
            }`}
          >
            {missingTriggerCount}
          </p>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            {missingTriggerCount > 0 ? 'Click Normalize Captions' : 'All captions verified'}
          </p>
        </div>
      </section>

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800/80 rounded-lg">
          {(
            [
              { id: 'all', label: `All (${items.length})` },
              {
                id: 'flagged',
                label: `Flagged Masks (${items.filter((i) => isMaskFlagged(i.fgRatio)).length})`,
              },
              {
                id: 'missing_trigger',
                label: `Missing [trigger] (${missingTriggerCount})`,
              },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setFilterMode(tab.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                filterMode === tab.id
                  ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <label className="inline-flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
            <span>Min short side</span>
            <input
              type="number"
              min={256}
              max={1024}
              step={64}
              value={minShortSide}
              onChange={(e) => {
                const nextMin = Number(e.target.value) || 512;
                setMinShortSide(nextMin);
                setItems((prev) =>
                  prev.map((item) => ({
                    ...item,
                    skippedSmall: Math.min(item.width, item.height) < nextMin,
                  }))
                );
              }}
              className="w-20 rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2 py-1 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
            />
          </label>

          <button
            type="button"
            onClick={() => setShowMaskOverlay((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            {showMaskOverlay ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            {showMaskOverlay ? 'Mask Overlay On' : 'Mask Overlay Off'}
          </button>

          <button
            type="button"
            onClick={() => {
              setItems(SAMPLE_DATASET_ITEMS);
              setSelectedId(SAMPLE_DATASET_ITEMS[0].id);
            }}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Samples
          </button>
        </div>
      </div>

      {/* Contact Sheet + Selected Inspector */}
      <section className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-start">
        <div className="lg:col-span-7 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {visibleItems.length === 0 ? (
            <div className="sm:col-span-2 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-10 text-center">
              <p className="text-sm font-medium text-slate-900 dark:text-slate-100">No items match this filter</p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Switch back to All to view the full dataset contact sheet.
              </p>
            </div>
          ) : (
            visibleItems.map((item) => {
              const flagged = isMaskFlagged(item.fgRatio);
              const isSelected = activeItem?.id === item.id;
              return (
                <div
                  key={item.id}
                  onClick={() => setSelectedId(item.id)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setSelectedId(item.id);
                    }
                  }}
                  className={`cursor-pointer bg-white dark:bg-slate-900 rounded-lg border overflow-hidden transition-colors ${
                    isSelected
                      ? 'border-slate-900 dark:border-slate-300 ring-1 ring-slate-900 dark:ring-slate-300'
                      : 'border-slate-200 dark:border-slate-800 hover:border-slate-400 dark:hover:border-slate-600'
                  }`}
                >
                  <div className="relative aspect-square bg-slate-100 dark:bg-slate-950 overflow-hidden">
                    <img
                      src={item.previewUrl}
                      alt={item.sanitizedStem}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-cover"
                    />
                    {showMaskOverlay && item.maskIncluded && (
                      <div
                        className="absolute inset-0 pointer-events-none"
                        style={{
                          background: `radial-gradient(ellipse ${Math.round(
                            35 + item.fgRatio * 55
                          )}% ${Math.round(45 + item.fgRatio * 45)}% at 50% 48%, transparent 52%, rgba(200, 30, 30, 0.45) 75%)`,
                        }}
                      />
                    )}
                    <div
                      className={`absolute inset-0 pointer-events-none border-4 ${
                        !item.maskIncluded
                          ? 'border-slate-400/60'
                          : flagged
                            ? 'border-red-500'
                            : 'border-emerald-500'
                      }`}
                    />
                    <div className="absolute bottom-2 inset-x-2 bg-slate-950/85 text-white px-2.5 py-1.5 rounded text-xs font-mono tabular-nums flex items-center justify-between gap-2">
                      <span className="truncate">{item.sanitizedStem}</span>
                      <span className="shrink-0">
                        {item.maskIncluded
                          ? `${Math.round(item.fgRatio * 100)}%${flagged ? ' !' : ''}`
                          : 'mask off'}
                      </span>
                    </div>
                  </div>
                  <div className="p-3.5 space-y-1.5">
                    <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
                      <span>
                        {item.width}×{item.height} · {item.ext}
                      </span>
                      <span
                        className={
                          !item.maskIncluded
                            ? 'text-slate-500 dark:text-slate-400'
                            : flagged
                              ? 'text-red-600 dark:text-red-400 font-medium'
                              : 'text-emerald-700 dark:text-emerald-400 font-medium'
                        }
                      >
                        {!item.maskIncluded
                          ? 'Mask dropped'
                          : flagged
                            ? 'Flagged coverage'
                            : 'Nominal mask'}
                      </span>
                    </div>
                    <p className="text-xs text-slate-700 dark:text-slate-300 line-clamp-2 leading-relaxed">
                      {item.caption}
                    </p>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* Selected Image QA Editor */}
        <div className="lg:col-span-5 space-y-6">
          {activeItem && (
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-5">
              <div className="flex items-center justify-between border-b border-slate-100 dark:border-slate-800 pb-3">
                <div>
                  <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                    Sidecar Caption &amp; Mask QA
                  </h2>
                  <p className="text-xs font-mono text-slate-500 dark:text-slate-400 mt-0.5">
                    {activeItem.sanitizedStem}.txt · {activeItem.width}×{activeItem.height}
                  </p>
                </div>
                {activeItem.caption.includes('[trigger]') ? (
                  <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700 dark:text-emerald-400">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Trigger OK
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-xs font-medium text-red-600 dark:text-red-400">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    Missing [trigger]
                  </span>
                )}
              </div>

              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Caption Text (describe variable traits only; bind identity to [trigger])
                </span>
                <textarea
                  rows={5}
                  value={activeItem.caption}
                  onChange={(e) =>
                    handleUpdateItem(activeItem.id, { caption: e.target.value })
                  }
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 p-3 text-sm leading-relaxed text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>

              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() =>
                    handleUpdateItem(activeItem.id, {
                      caption: normalizeCaption(activeItem.caption),
                    })
                  }
                  className="px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 rounded-md hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors shrink-0"
                >
                  Apply _normalize_caption()
                </button>
                <span className="text-xs font-mono text-slate-500 dark:text-slate-400 truncate">
                  Resolved: &ldquo;{activeItem.caption.replace(/\[trigger\]/g, triggerWord).slice(0, 36)}…&rdquo;
                </span>
              </div>

              <div className="pt-4 border-t border-slate-100 dark:border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                    BiRefNet Foreground Coverage QA
                  </span>
                  <span className="font-mono text-xs tabular-nums text-slate-700 dark:text-slate-300">
                    {Math.round(activeItem.fgRatio * 100)}% (safe: 15%–85%)
                  </span>
                </div>
                <input
                  type="range"
                  min={5}
                  max={95}
                  value={Math.round(activeItem.fgRatio * 100)}
                  onChange={(e) =>
                    handleUpdateItem(activeItem.id, {
                      fgRatio: Number(e.target.value) / 100,
                    })
                  }
                  className="w-full accent-slate-900 dark:accent-slate-200"
                />
                <div className="flex items-center justify-between pt-1">
                  <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={activeItem.maskIncluded}
                      onChange={(e) =>
                        handleUpdateItem(activeItem.id, { maskIncluded: e.target.checked })
                      }
                      className="h-4 w-4 rounded border-slate-300 dark:border-slate-600 accent-slate-900 dark:accent-slate-200"
                    />
                    Include mask in training loss (mask_min_value: 0.1)
                  </label>
                </div>
                {activeItem.maskIncluded && isMaskFlagged(activeItem.fgRatio) && (
                  <p className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-950/35 border border-red-200 dark:border-red-800/70 rounded-md p-3 leading-relaxed">
                    Coverage is outside 15%–85%. Per QA Gate, inspect the BiRefNet silhouette and
                    either re-mask or drop this mask before starting G4 training.
                  </p>
                )}
              </div>
            </div>
          )}

          {/* VLM System Prompt Reference */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5">
            <button
              type="button"
              onClick={() => setShowPromptRef((v) => !v)}
              className="w-full flex items-center justify-between text-left"
            >
              <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                OpenRouter VLM Captioning System Prompt
              </span>
              <span className="text-xs text-slate-500 dark:text-slate-400">
                {showPromptRef ? 'Hide' : 'Inspect'}
              </span>
            </button>
            {showPromptRef && (
              <p className="mt-3 pt-3 border-t border-slate-100 dark:border-slate-800 text-xs font-mono leading-relaxed text-slate-700 dark:text-slate-300">
                {CAPTION_SYSTEM_PROMPT}
              </p>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};

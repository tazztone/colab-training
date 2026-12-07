import React, { useRef, useState } from 'react';
import {
  FileCheck2,
  Upload,
  CheckCircle2,
  XCircle,
  ShieldCheck,
  HardDrive,
} from 'lucide-react';
import {
  SYNC_EXTENSIONS,
  SafetensorsValidationResult,
  createFixtureBuffer,
  validateSafetensorsBuffer,
} from '../lib/safetensors';

export const SyncVerifyView: React.FC = () => {
  const [result, setResult] = useState<SafetensorsValidationResult>(() => {
    const fixture = createFixtureBuffer('valid');
    return validateSafetensorsBuffer(fixture.buffer, fixture.name);
  });
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const runFixture = (kind: 'valid' | 'truncated' | 'corrupt_json' | 'empty') => {
    const fixture = createFixtureBuffer(kind);
    setResult(validateSafetensorsBuffer(fixture.buffer, fixture.name));
  };

  const handleFileUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    const buffer = await file.arrayBuffer();
    setResult(validateSafetensorsBuffer(buffer, file.name));
  };

  return (
    <div className="space-y-8">
      <section className="max-w-2xl">
        <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
          sync_to_drive.py · Safetensors Binary Header Verification · Atomic Copy Protocol
        </p>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100 sm:text-3xl [text-wrap:balance]">
          Checkpoint Integrity &amp; Drive Sync Inspector
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
          Validate any <code className="text-xs text-slate-800 dark:text-slate-200">.safetensors</code> LoKr checkpoint in-browser
          using the exact binary header length and exact byte-offset check enforced by{' '}
          <code className="text-xs text-slate-800 dark:text-slate-200">DriveSyncWatcher</code> before syncing from NVMe to Google Drive.
        </p>
      </section>

      <section className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-start">
        {/* Left: Validator Input & Fixtures */}
        <div className="lg:col-span-7 space-y-6">
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 dark:border-slate-800 pb-4">
              <div className="flex items-center gap-2">
                <FileCheck2 className="w-4 h-4 text-slate-700 dark:text-slate-300" />
                <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Safetensors Binary Validator
                </h2>
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".safetensors"
                onChange={(e) => handleFileUpload(e.target.files)}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white dark:text-slate-950 bg-slate-900 dark:bg-slate-100 rounded-md hover:bg-slate-800 dark:hover:bg-white transition-colors whitespace-nowrap shrink-0"
              >
                <Upload className="w-3.5 h-3.5" />
                Inspect .safetensors File
              </button>
            </div>

            <div>
              <p className="text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
                Run built-in unit test fixtures (from tests/test_sync_and_runner.py):
              </p>
              <div className="flex flex-wrap gap-2">
                {(
                  [
                    { id: 'valid', label: 'Valid LoKr Checkpoint' },
                    { id: 'truncated', label: 'Truncated Mid-Write (-32B)' },
                    { id: 'corrupt_json', label: 'Corrupt JSON Header' },
                    { id: 'empty', label: 'Empty 0-Byte File' },
                  ] as const
                ).map((fix) => (
                  <button
                    key={fix.id}
                    type="button"
                    onClick={() => runFixture(fix.id)}
                    className="px-3 py-1.5 text-xs font-medium rounded-md bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                  >
                    {fix.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Result Panel */}
            <div
              className={`rounded-lg border p-5 space-y-4 ${
                result.valid
                  ? 'bg-emerald-50/50 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-800/70'
                  : 'bg-red-50/50 dark:bg-red-950/30 border-red-200 dark:border-red-800/70'
              }`}
            >
              <div className="flex items-start gap-3">
                {result.valid ? (
                  <CheckCircle2 className="w-5 h-5 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                ) : (
                  <XCircle className="w-5 h-5 text-red-600 dark:text-red-400 shrink-0 mt-0.5" />
                )}
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
                      {result.fileName}
                    </span>
                    <span
                      className={`text-xs font-semibold ${
                        result.valid ? 'text-emerald-700 dark:text-emerald-400' : 'text-red-700 dark:text-red-400'
                      }`}
                    >
                      {result.valid ? 'VALID — Eligible for Sync' : 'REJECTED — Sync Skipped'}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-700 dark:text-slate-300">{result.reason}</p>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 border-t border-slate-200/70 dark:border-slate-700/70 text-xs font-mono tabular-nums">
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block font-sans">Actual Bytes</span>
                  <span className="text-slate-900 dark:text-slate-100 font-semibold">
                    {result.totalBytes.toLocaleString()}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block font-sans">Header Bytes</span>
                  <span className="text-slate-900 dark:text-slate-100 font-semibold">
                    {result.headerLength !== undefined ? result.headerLength.toLocaleString() : '—'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block font-sans">Expected Total</span>
                  <span className="text-slate-900 dark:text-slate-100 font-semibold">
                    {result.expectedTotalBytes !== undefined
                      ? result.expectedTotalBytes.toLocaleString()
                      : '—'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 dark:text-slate-400 block font-sans">Tensors</span>
                  <span className="text-slate-900 dark:text-slate-100 font-semibold">
                    {result.tensorCount !== undefined ? result.tensorCount : '—'}
                  </span>
                </div>
              </div>

              {result.metadata && Object.keys(result.metadata).length > 0 && (
                <div className="pt-3 border-t border-slate-200/70 dark:border-slate-700/70">
                  <p className="text-xs font-medium text-slate-600 dark:text-slate-400 mb-1.5">__metadata__</p>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs font-mono text-slate-700 dark:text-slate-300">
                    {Object.entries(result.metadata).map(([k, v]) => (
                      <span key={k}>
                        {k}={v}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {result.tensors && result.tensors.length > 0 && (
                <div className="pt-3 border-t border-slate-200/70 dark:border-slate-700/70 overflow-x-auto">
                  <p className="text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
                    Tensor Offset Table (first {result.tensors.length})
                  </p>
                  <table className="w-full text-left font-mono text-xs tabular-nums">
                    <thead>
                      <tr className="text-slate-500 dark:text-slate-400 border-b border-slate-200 dark:border-slate-700">
                        <th className="py-1.5 pr-3">Tensor Key</th>
                        <th className="py-1.5 px-2">DType</th>
                        <th className="py-1.5 px-2">Shape</th>
                        <th className="py-1.5 pl-2 text-right">Byte Range</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/50 dark:divide-slate-700/50 text-slate-800 dark:text-slate-200">
                      {result.tensors.map((t) => (
                        <tr key={t.name}>
                          <td className="py-1.5 pr-3">{t.name}</td>
                          <td className="py-1.5 px-2">{t.dtype}</td>
                          <td className="py-1.5 px-2">[{t.shape.join(', ')}]</td>
                          <td className="py-1.5 pl-2 text-right">
                            [{t.offsets[0]}, {t.offsets[1]}]
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right: Crash-Safe Drive Sync Protocol */}
        <div className="lg:col-span-5 space-y-6">
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
            <div className="flex items-center gap-2 border-b border-slate-100 dark:border-slate-800 pb-3">
              <ShieldCheck className="w-4 h-4 text-slate-700 dark:text-slate-300" />
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Crash-Safe Atomic Sync Guarantees
              </h2>
            </div>

            <ol className="space-y-3 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              <li>
                <span className="font-semibold text-slate-900 dark:text-slate-100">01. Local NVMe First</span> — Active
                datasets, latent caches, logs, and step checkpoints write exclusively to{' '}
                <code className="text-slate-800 dark:text-slate-200">/content/work/</code> so Drive FUSE never stalls
                G4 Blackwell tensor cores.
              </li>
              <li>
                <span className="font-semibold text-slate-900 dark:text-slate-100">02. Stability Check</span> — Background{' '}
                <code className="text-slate-800 dark:text-slate-200">DriveSyncWatcher</code> polls every 30s, requiring
                minimum 5.0s file age and an unchanged 2.0s re-stat signature before copying.
              </li>
              <li>
                <span className="font-semibold text-slate-900 dark:text-slate-100">03. Binary Header Gate</span> — Any{' '}
                <code className="text-slate-800 dark:text-slate-200">.safetensors</code> file failing exact uint64 header
                parsing or total byte-length verification is skipped until complete.
              </li>
              <li>
                <span className="font-semibold text-slate-900 dark:text-slate-100">04. Atomic .tmp + fsync</span> — Files
                stream in 1 MiB chunks to a sibling <code className="text-slate-800 dark:text-slate-200">.tmp</code> file,
                verify exact byte size, call <code className="text-slate-800 dark:text-slate-200">os.fsync()</code>, and
                swap atomically via <code className="text-slate-800 dark:text-slate-200">os.replace()</code>.
              </li>
              <li>
                <span className="font-semibold text-slate-900 dark:text-slate-100">05. Guaranteed Final Flush</span> — On
                normal exit, <code className="text-slate-800 dark:text-slate-200">SIGTERM</code>, or{' '}
                <code className="text-slate-800 dark:text-slate-200">KeyboardInterrupt</code>, the watcher runs a zero-age
                final sync pass before exiting.
              </li>
            </ol>
          </div>

          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-3">
            <div className="flex items-center gap-2">
              <HardDrive className="w-4 h-4 text-slate-700 dark:text-slate-300" />
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Synced Artifact Allowlist</h3>
            </div>
            <p className="text-xs font-mono text-slate-700 dark:text-slate-300 leading-relaxed">
              {SYNC_EXTENSIONS.join(' · ')}
            </p>
            <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
              Base MOSS-Image &amp; Qwen3.5 weights (~20–29 GB) are never synced to Drive; Colab pulls
              them directly from Hugging Face onto NVMe via{' '}
              <code className="text-slate-700 dark:text-slate-200">HF_XET_HIGH_PERFORMANCE=1</code>.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};

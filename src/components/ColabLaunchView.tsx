import React, { useEffect, useState } from 'react';
import {
  Copy,
  Check,
  Terminal,
  BookOpen,
  CheckSquare,
  AlertTriangle,
  Laptop,
  Globe,
  Clock,
  Bell,
} from 'lucide-react';
import {
  JobFormState,
  QueueMode,
  FallbackStrategy,
  buildCliCommands,
  buildColabCliCommands,
  buildQueueCliCommand,
  HARDWARE_PROFILES,
} from '../lib/mossConfig';

interface ColabLaunchViewProps {
  state: JobFormState;
}

type LaunchMode = 'local_cli' | 'notebook';

const COMFYUI_EVAL_ROWS = [
  { param: 'Base Checkpoint', value: 'MOSS-Image-SFT (bf16 fused · Comfy-Org/MOSS-Image)' },
  { param: 'Sampler & Scheduler', value: 'res_multistep + simple' },
  { param: 'Steps', value: '30–35 (without Turbo LoRA first)' },
  { param: 'CFG Scale', value: '3.0–4.0' },
  { param: 'Shift', value: '5.0' },
  { param: 'Skip-Layer Guidance', value: 'Layer 22 (matches uncond_skip_layers: [22])' },
  { param: 'LoKr Weight', value: '0.85–1.0 (keeps proj.qkv fused on save)' },
  {
    param: 'Optional Speed Stack',
    value: 'SFT-matched 8-step DMD Turbo LoRA (8–12 steps, CFG 1.5–2.0) after picking best step',
  },
];

export const ColabLaunchView: React.FC<ColabLaunchViewProps> = ({ state }) => {
  const [launchMode, setLaunchMode] = useState<LaunchMode>('local_cli');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [trainVariant, setTrainVariant] = useState<'live' | 'dry_run'>('live');

  const safeRunName = state.runName.trim() || 'my_char_v1';
  const [sessionName, setSessionName] = useState<string>('moss-lokr');
  const [driveDatasetZip, setDriveDatasetZip] = useState<string>(
    `/content/drive/MyDrive/datasets/${safeRunName}.zip`
  );
  const [driveCacheDir, setDriveCacheDir] = useState<string>(
    `/content/drive/MyDrive/datasets/${safeRunName}_prepped`
  );
  const [localZipPath, setLocalZipPath] = useState<string>(`./${safeRunName}.zip`);
  const [localQaDir, setLocalQaDir] = useState<string>('./qa_review');
  const [captionModel, setCaptionModel] = useState<string>('google/gemini-2.5-flash');
  const [includeCaption, setIncludeCaption] = useState<boolean>(true);
  const [includeMasks, setIncludeMasks] = useState<boolean>(state.useMasks);

  // GPU Wait Queue state
  const [queueMode, setQueueMode] = useState<QueueMode>('train-and-stop');
  const [fallbackStrategy, setFallbackStrategy] = useState<FallbackStrategy>('windowed');
  const [gpuOrder, setGpuOrder] = useState<string>('G4,A100,L4');
  const [tierWaitMin, setTierWaitMin] = useState<number>(60);
  const [pollMin, setPollMin] = useState<number>(5);
  const [maxPollMin, setMaxPollMin] = useState<number>(15);
  const [maxWaitHours, setMaxWaitHours] = useState<number>(6);
  const [queueLogFile, setQueueLogFile] = useState<string>('./queue.log');
  const [webhookMode, setWebhookMode] = useState<'none' | 'env' | 'flag'>('env');
  const [notifyUrl, setNotifyUrl] = useState<string>('');

  useEffect(() => {
    setIncludeMasks(state.useMasks);
  }, [state.useMasks]);

  const profile = HARDWARE_PROFILES[state.profileKey];
  const { prepCmd, runCmd, agyPrompt } = buildCliCommands(state);
  const colabCli = buildColabCliCommands(state, {
    sessionName,
    driveDatasetZip,
    driveCacheDir,
    localZipPath,
    localQaDir,
    captionModel,
    includeCaption,
    includeMasks,
  });
  const queueCmd = buildQueueCliCommand(state, {
    sessionName,
    mode: queueMode,
    fallbackStrategy,
    gpuOrder,
    tierWaitMin,
    pollMin,
    maxPollMin,
    maxWaitHours,
    driveDatasetZip,
    driveCacheDir,
    logFile: queueLogFile,
    webhookMode,
    notifyUrl,
  });

  const hasMissingFields = !sessionName.trim() || !driveDatasetZip.trim();

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Ignore clipboard restrictions inside sandboxed iframes
    }
  };

  const cell2VerifySnippet = `# Cell 2 (G4 Blackwell SM 12.0 & CUDA 12.8+ verification)
import torch, subprocess
cap = torch.cuda.get_device_capability()
print(f"GPU: {torch.cuda.get_device_name(0)} | SM: {cap} | CUDA: {torch.version.cuda}")
assert cap >= (8, 0), "MOSS-Image requires Ampere+ (SM >= 8.0)"
if cap >= (12, 0):
    print("Blackwell sm_120 detected: using native PyTorch SDPA + FP32 AdamW (no legacy xformers)")`;

  interface CommandBlock {
    id: string;
    title: string;
    subtitle: string;
    code: string;
    hasTrainToggle?: boolean;
  }

  const notebookBlocks: CommandBlock[] = [
    {
      id: 'prep',
      title: '01. Stage & Prep Dataset on Local NVMe',
      subtitle: 'Unzip, fix EXIF rotation, caption with OpenRouter VLM, mirror cache to Drive',
      code: prepCmd,
    },
    {
      id: 'run',
      title: `02. Launch Supervised Training (${profile.label})`,
      subtitle:
        'Renders validated YAML, enforces MOSS-Image invariants + G4 saturation flags, and runs crash-safe Drive sync',
      code: runCmd,
    },
    {
      id: 'agy',
      title: '03. Optional Antigravity CLI (agy) Prompt',
      subtitle: 'Run `cd /content/trainer && agy` in Colab Terminal and paste',
      code: agyPrompt,
    },
    {
      id: 'sm120',
      title: '04. Blackwell (sm_120) Kernel & CUDA 12.8+ Check',
      subtitle: 'Verify native PyTorch SDPA support before starting a G4 training job',
      code: cell2VerifySnippet,
    },
  ];

  const localCliBlocks: CommandBlock[] = [
    {
      id: 'cli-install',
      title: '00. One-Time Local Setup & Auth',
      subtitle: 'Install google-colab-cli on macOS/Linux/WSL and authenticate once via OAuth',
      code: colabCli.installAuthCmd,
    },
    {
      id: 'cli-up',
      title: `01. Provision ${profile.colabGpu} High-RAM & Bootstrap`,
      subtitle:
        'Runs colab new --high-mem, colab drivemount, clones trainer + pinned ai-toolkit, and uploads local .env (chmod 600)',
      code: colabCli.upCmd,
    },
    {
      id: 'cli-upload',
      title: '02. Optional: Upload Local .zip to Drive',
      subtitle:
        'Skip if you already uploaded to Drive first; stages on NVMe then atomically copies into /content/drive/MyDrive/',
      code: colabCli.uploadDatasetCmd,
    },
    {
      id: 'cli-prep',
      title: '03. Stage & Prep Dataset on Local NVMe',
      subtitle:
        'Reads dataset archive from Drive, normalizes EXIF on /content/work/, captions/masks, and mirrors prep cache to Drive',
      code: colabCli.prepCmd,
    },
    {
      id: 'cli-qa',
      title: '04. Mandatory QA Gate (Local Review Pause)',
      subtitle:
        'Prints 3 sample .txt captions in your terminal and downloads mask_preview.jpg locally before spending training CCUs',
      code: colabCli.qaCmd,
    },
    {
      id: 'cli-train',
      title: `05. ${trainVariant === 'dry_run' ? 'Dry-Run Config Check' : 'Supervised Training'} (${profile.label})`,
      subtitle:
        'Validates MOSS-Image invariants and runs crash-safe 30s DriveSyncWatcher with guaranteed final flush',
      code: trainVariant === 'dry_run' ? colabCli.dryRunCmd : colabCli.trainCmd,
      hasTrainToggle: true,
    },
    {
      id: 'cli-samples',
      title: '06. Pull Mid-Run Sample Grids & Tail Log',
      subtitle:
        'Inspect sample outputs locally every 200–250 steps and stop early if facial distortion appears',
      code: colabCli.pullSamplesCmd,
    },
    {
      id: 'cli-stop',
      title: '07. Terminate Runtime (Stop CCU Billing)',
      subtitle:
        'Immediately shuts down the remote Colab VM once final checkpoints and train.log sync to Google Drive',
      code: colabCli.stopCmd,
    },
  ];

  return (
    <div className="space-y-8">
      {/* Header + Segmented Mode Switcher */}
      <section className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-2xl">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            google-colab-cli · colab_launch.ipynb · ComfyUI v0.42.0+ Evaluation
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100 sm:text-3xl [text-wrap:balance]">
            Colab Launch &amp; Evaluation Runbook
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            Synced live with your{' '}
            <span className="font-medium text-slate-900 dark:text-slate-100">{profile.label}</span> job (
            <code className="text-xs text-slate-800 dark:text-slate-200">--gpu {profile.colabGpu}</code>). Keep datasets
            and finished LoKr checkpoints on Google Drive while staging active training on{' '}
            <code className="text-xs text-slate-800 dark:text-slate-200">/content/work/</code> NVMe.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <div
            role="tablist"
            aria-label="Colab Launch Mode"
            className="inline-flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700 rounded-lg"
          >
            <button
              type="button"
              role="tab"
              aria-selected={launchMode === 'local_cli'}
              onClick={() => setLaunchMode('local_cli')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                launchMode === 'local_cli'
                  ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              <Laptop className="w-3.5 h-3.5" />
              Local CLI (google-colab-cli)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={launchMode === 'notebook'}
              onClick={() => setLaunchMode('notebook')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                launchMode === 'notebook'
                  ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              <Globe className="w-3.5 h-3.5" />
              Colab Notebook
            </button>
          </div>

          {launchMode === 'local_cli' && (
            <button
              type="button"
              onClick={() => handleCopy('full-runbook', colabCli.fullRunbook)}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white dark:text-slate-950 bg-slate-900 dark:bg-slate-100 rounded-md hover:bg-slate-800 dark:hover:bg-white transition-colors whitespace-nowrap shrink-0"
            >
              {copiedId === 'full-runbook' ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400 dark:text-emerald-600" />
                  Runbook Copied
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  Copy Full Runbook
                </>
              )}
            </button>
          )}
        </div>
      </section>

      {/* Local CLI Session & Drive Parameters */}
      {launchMode === 'local_cli' && (
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-5">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between border-b border-slate-100 dark:border-slate-800 pb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Local CLI Session &amp; Google Drive Paths
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Upload your archive to Drive beforehand, or push a local .zip with Step 02. Local
                secrets stay in <code className="text-slate-700 dark:text-slate-200">.env</code> and upload strictly to{' '}
                <code className="text-slate-700 dark:text-slate-200">/content/work/.env</code> (chmod 600).
              </p>
            </div>
            <span className="font-mono text-xs tabular-nums text-slate-600 dark:text-slate-400 shrink-0">
              GPU: {profile.colabGpu} · High-RAM · {profile.ccuPerHour}
            </span>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
            <label className="block">
              <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Colab Session Name</span>
              <input
                type="text"
                value={sessionName}
                onChange={(e) => setSessionName(e.target.value)}
                placeholder="moss-lokr"
                className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
              />
            </label>

            <label className="block">
              <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Drive Dataset Archive (.zip)</span>
              <input
                type="text"
                value={driveDatasetZip}
                onChange={(e) => setDriveDatasetZip(e.target.value)}
                placeholder="/content/drive/MyDrive/datasets/my_char_v1.zip"
                className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
              />
            </label>

            <label className="block">
              <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Local .zip Path (Optional Upload)</span>
              <input
                type="text"
                value={localZipPath}
                onChange={(e) => setLocalZipPath(e.target.value)}
                placeholder="./my_char_v1.zip"
                className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
              />
            </label>

            <label className="block">
              <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Local QA Review Folder</span>
              <input
                type="text"
                value={localQaDir}
                onChange={(e) => setLocalQaDir(e.target.value)}
                placeholder="./qa_review"
                className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
              />
            </label>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4 items-end pt-1">
            <label className="block lg:col-span-2">
              <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Drive Prep Cache Directory</span>
              <input
                type="text"
                value={driveCacheDir}
                onChange={(e) => setDriveCacheDir(e.target.value)}
                className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
              />
            </label>

            <label className="block">
              <span className="text-xs font-medium text-slate-700 dark:text-slate-300">OpenRouter Caption Model</span>
              <input
                type="text"
                value={captionModel}
                onChange={(e) => setCaptionModel(e.target.value)}
                disabled={!includeCaption}
                className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 disabled:bg-slate-50 dark:disabled:bg-slate-900 disabled:text-slate-400 dark:disabled:text-slate-500 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
              />
            </label>

            <div className="flex flex-wrap items-center gap-4 pb-2">
              <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer whitespace-nowrap">
                <input
                  type="checkbox"
                  checked={includeCaption}
                  onChange={(e) => setIncludeCaption(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-300 dark:border-slate-600 accent-slate-900 dark:accent-slate-200"
                />
                <span>--caption</span>
              </label>
              <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer whitespace-nowrap">
                <input
                  type="checkbox"
                  checked={includeMasks}
                  onChange={(e) => setIncludeMasks(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-300 dark:border-slate-600 accent-slate-900 dark:accent-slate-200"
                />
                <span>--mask (BiRefNet)</span>
              </label>
            </div>
          </div>

          {hasMissingFields && (
            <div className="rounded-md border border-amber-200 dark:border-amber-800/70 bg-amber-50/70 dark:bg-amber-950/35 px-4 py-3 text-xs text-amber-900 dark:text-amber-200 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0" />
              <span>
                Enter both a Colab session name and a Google Drive dataset path so generated CLI
                commands target the right runtime and archive.
              </span>
            </div>
          )}
        </section>
      )}

      {/* Polite GPU Wait Queue (Peak-Hour & Overnight Runner) */}
      {launchMode === 'local_cli' && (
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-100 dark:border-slate-800 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                <Clock className="w-4 h-4 text-slate-700 dark:text-slate-300 shrink-0" />
                Polite GPU Wait Queue (Overnight &amp; Peak-Hour Runner)
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Retries scarce Colab capacity over hours with jittered backoff, cleans up{' '}
                <code className="text-slate-700 dark:text-slate-300">ReadTimeout</code> orphan
                sessions, and sends optional ntfy / Discord / Slack alerts.
              </p>
            </div>
            <button
              type="button"
              onClick={() => handleCopy('cli-queue', queueCmd)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-slate-900 dark:bg-slate-100 dark:text-slate-900 rounded-md hover:bg-slate-800 dark:hover:bg-slate-200 transition-colors whitespace-nowrap shrink-0 self-start lg:self-auto"
            >
              {copiedId === 'cli-queue' ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400 dark:text-emerald-600" />
                  Queue Command Copied
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  Copy Queue Command
                </>
              )}
            </button>
          </div>

          <div className="p-6 space-y-5">
            <div className="flex flex-wrap items-center gap-6">
              <div className="space-y-1.5">
                <span className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  After GPU Allocates
                </span>
                <div className="inline-flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-lg">
                  <button
                    type="button"
                    onClick={() => setQueueMode('train-and-stop')}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      queueMode === 'train-and-stop'
                        ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                        : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                    }`}
                  >
                    Auto-Train &amp; Stop
                  </button>
                  <button
                    type="button"
                    onClick={() => setQueueMode('provision-only')}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      queueMode === 'provision-only'
                        ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                        : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                    }`}
                  >
                    Provision &amp; Notify
                  </button>
                </div>
              </div>

              <div className="space-y-1.5">
                <span className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  GPU Selection Policy
                </span>
                <div className="inline-flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-lg">
                  {(
                    [
                      { id: 'windowed', label: 'Tiered Fallback' },
                      { id: 'strict', label: `Strict (${profile.colabGpu} Only)` },
                      { id: 'cycle', label: 'Cycle Tiers' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setFallbackStrategy(opt.id)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                        fallbackStrategy === opt.id
                          ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300 flex items-center gap-1.5">
                  <Bell className="w-3.5 h-3.5 text-slate-500 dark:text-slate-400" />
                  Webhook Alerts
                </span>
                <div className="inline-flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-lg">
                  {(
                    [
                      { id: 'env', label: 'From .env' },
                      { id: 'flag', label: 'Inline URL' },
                      { id: 'none', label: 'Terminal Only' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setWebhookMode(opt.id)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                        webhookMode === opt.id
                          ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  GPU Preference Order
                </span>
                <input
                  type="text"
                  value={fallbackStrategy === 'strict' ? profile.colabGpu : gpuOrder}
                  onChange={(e) => setGpuOrder(e.target.value)}
                  disabled={fallbackStrategy === 'strict'}
                  placeholder="G4,A100,L4"
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 disabled:bg-slate-50 dark:disabled:bg-slate-900 disabled:text-slate-400 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Fallback Window (min)
                </span>
                <input
                  type="number"
                  min={5}
                  max={360}
                  value={tierWaitMin}
                  onChange={(e) => setTierWaitMin(Math.max(5, Number(e.target.value) || 60))}
                  disabled={fallbackStrategy !== 'windowed'}
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100 disabled:bg-slate-50 dark:disabled:bg-slate-900 disabled:text-slate-400 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Poll Interval (min)
                </span>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={pollMin}
                  onChange={(e) => {
                    const next = Math.max(1, Number(e.target.value) || 5);
                    setPollMin(next);
                    if (maxPollMin < next) setMaxPollMin(next);
                  }}
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Max Wait (hours)
                </span>
                <input
                  type="number"
                  min={0.5}
                  max={24}
                  step={0.5}
                  value={maxWaitHours}
                  onChange={(e) => setMaxWaitHours(Math.max(0.5, Number(e.target.value) || 6))}
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Local Log File
                </span>
                <input
                  type="text"
                  value={queueLogFile}
                  onChange={(e) => setQueueLogFile(e.target.value)}
                  placeholder="./queue.log"
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>
            </div>

            {webhookMode === 'flag' && (
              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Webhook URL (ntfy.sh, Discord, or Slack)
                </span>
                <input
                  type="url"
                  value={notifyUrl}
                  onChange={(e) => setNotifyUrl(e.target.value)}
                  placeholder="https://ntfy.sh/your-private-topic"
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>
            )}

            <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
              {queueMode === 'train-and-stop' ? (
                <>
                  <span className="font-semibold text-slate-900 dark:text-slate-100">
                    QA-Safe Unattended Mode:
                  </span>{' '}
                  Restores your pre-verified captions/masks from{' '}
                  <code className="text-slate-800 dark:text-slate-200">{driveCacheDir}</code> onto
                  NVMe (verifying <code className="text-slate-800 dark:text-slate-200">[trigger]</code>{' '}
                  without re-calling OpenRouter), runs{' '}
                  <code className="text-slate-800 dark:text-slate-200">
                    --profile {fallbackStrategy === 'strict' ? state.profileKey : 'auto'}
                  </code>
                  , and guarantees <code className="text-slate-800 dark:text-slate-200">colab stop</code>{' '}
                  when training ends or fails.
                </>
              ) : (
                <>
                  <span className="font-semibold text-slate-900 dark:text-slate-100">
                    Provision &amp; Notify Mode:
                  </span>{' '}
                  Acquires and bootstraps the runtime, mounts Drive, uploads{' '}
                  <code className="text-slate-800 dark:text-slate-200">/content/work/.env</code>, and
                  alerts you so you can run Steps 03–07 interactively.
                </>
              )}
            </p>
          </div>

          <pre className="px-6 py-5 border-t border-slate-100 dark:border-slate-800 text-xs font-mono leading-relaxed text-slate-800 dark:text-slate-200 overflow-x-auto bg-slate-50/40 dark:bg-slate-950/60">
            {queueCmd}
          </pre>
        </section>
      )}

      {/* Command Blocks */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {(launchMode === 'local_cli' ? localCliBlocks : notebookBlocks).map((block) => (
          <div
            key={block.id}
            className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden flex flex-col"
          >
            <div className="px-5 py-4 border-b border-slate-100 dark:border-slate-800 flex items-start justify-between gap-4">
              <div className="min-w-0">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                  <Terminal className="w-3.5 h-3.5 text-slate-600 dark:text-slate-400 shrink-0" />
                  <span className="truncate">{block.title}</span>
                </h2>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400 leading-relaxed">{block.subtitle}</p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                {block.hasTrainToggle && (
                  <div className="inline-flex items-center gap-0.5 p-0.5 bg-slate-100 dark:bg-slate-800 rounded-md border border-slate-200 dark:border-slate-700">
                    <button
                      type="button"
                      onClick={() => setTrainVariant('dry_run')}
                      className={`px-2 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                        trainVariant === 'dry_run'
                          ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                      }`}
                    >
                      Dry-Run
                    </button>
                    <button
                      type="button"
                      onClick={() => setTrainVariant('live')}
                      className={`px-2 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                        trainVariant === 'live'
                          ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                      }`}
                    >
                      Live
                    </button>
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => handleCopy(block.id, block.code)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-100 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                >
                  {copiedId === block.id ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy
                    </>
                  )}
                </button>
              </div>
            </div>
            <pre className="p-5 text-xs font-mono leading-relaxed text-slate-800 dark:text-slate-200 overflow-x-auto bg-slate-50/40 dark:bg-slate-950/70 flex-1">
              {block.code}
            </pre>
          </div>
        ))}
      </section>

      {/* ComfyUI Evaluation + Pre-Flight QA Checklist */}
      <section className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-start">
        <div className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-100 dark:border-slate-800 flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-slate-700 dark:text-slate-300" />
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              ComfyUI v0.42.0+ Evaluation Protocol
            </h2>
          </div>
          <div className="divide-y divide-slate-100 dark:divide-slate-800">
            {COMFYUI_EVAL_ROWS.map((row) => (
              <div
                key={row.param}
                className="px-6 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 text-sm"
              >
                <span className="font-medium text-slate-700 dark:text-slate-300 text-xs">{row.param}</span>
                <span className="font-mono text-xs text-slate-900 dark:text-slate-100 sm:text-right">{row.value}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
          <div className="flex items-center gap-2 border-b border-slate-100 dark:border-slate-800 pb-3">
            <CheckSquare className="w-4 h-4 text-slate-700 dark:text-slate-300" />
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">Mandatory QA Gates</h2>
          </div>
          <ul className="space-y-3 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            <li>
              <span className="font-semibold text-slate-900 dark:text-slate-100">Before Training:</span> Run{' '}
              <code className="text-slate-800 dark:text-slate-200">colab_cli.py qa</code> (or inspect 3 sample{' '}
              <code className="text-slate-800 dark:text-slate-200">.txt</code> captions directly) to verify{' '}
              <code className="text-slate-800 dark:text-slate-200">[trigger]</code> prefix and variable-only traits. If{' '}
              <code className="text-slate-800 dark:text-slate-200">--mask</code> was used, inspect{' '}
              <code className="text-slate-800 dark:text-slate-200">mask_preview.jpg</code> and drop flagged &lt;15% /
              &gt;85% masks.
            </li>
            <li>
              <span className="font-semibold text-slate-900 dark:text-slate-100">G4 CCU Protection:</span> Confirm
              dataset lives on local NVMe (<code className="text-slate-800 dark:text-slate-200">/content/work/dataset</code>
              ), <code className="text-slate-800 dark:text-slate-200">quantize: false</code>,{' '}
              <code className="text-slate-800 dark:text-slate-200">gradient_checkpointing: false</code>, and run{' '}
              <code className="text-slate-800 dark:text-slate-200">colab_cli.py stop</code> as soon as Drive sync
              completes.
            </li>
            <li>
              <span className="font-semibold text-slate-900 dark:text-slate-100">Mid-Run Check:</span> Pull sample grids
              every 200–250 steps via{' '}
              <code className="text-slate-800 dark:text-slate-200">colab_cli.py pull-samples</code> and stop early if
              facial distortion or overfitting appears.
            </li>
          </ul>
        </div>
      </section>
    </div>
  );
};

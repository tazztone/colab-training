import React, { useState } from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Copy,
  Check,
  Download,
  Cpu,
  Sliders,
} from 'lucide-react';
import {
  HARDWARE_PROFILES,
  MODEL_SATURATION_TABLE,
  JobFormState,
  ProfileKey,
  OptimizerChoice,
  auditJobConfiguration,
  computeSteps,
  renderMossConfig,
  selectHardwareProfile,
} from '../lib/mossConfig';

interface JobConfiguratorProps {
  state: JobFormState;
  onChange: (next: JobFormState) => void;
  onDownloadYaml: () => void;
}

const GPU_TEST_PRESETS = [
  { label: 'G4 RTX PRO 6000', name: 'NVIDIA RTX PRO 6000 Blackwell', vram: 97887, sm: '12.0' },
  { label: 'A100 80 GB', name: 'NVIDIA A100-SXM4-80GB', vram: 81920, sm: '8.0' },
  { label: 'A100 40 GB', name: 'NVIDIA A100-SXM4-40GB', vram: 40960, sm: '8.0' },
  { label: 'NVIDIA L4', name: 'NVIDIA L4', vram: 23034, sm: '8.9' },
  { label: 'Tesla T4 (Reject)', name: 'Tesla T4', vram: 15360, sm: '7.5' },
];

export const JobConfigurator: React.FC<JobConfiguratorProps> = ({
  state,
  onChange,
  onDownloadYaml,
}) => {
  const [copiedYaml, setCopiedYaml] = useState(false);
  const [simGpuName, setSimGpuName] = useState('NVIDIA RTX PRO 6000 Blackwell');
  const [simVram, setSimVram] = useState(97887);
  const [simSm, setSimSm] = useState('12.0');

  const activeProfile = HARDWARE_PROFILES[state.profileKey];
  const { yamlText } = renderMossConfig(state);
  const checks = auditJobConfiguration(state);

  const failCount = checks.filter((c) => c.status === 'fail').length;
  const warnCount = checks.filter((c) => c.status === 'warn').length;

  const parseSm = (val: string): [number, number] => {
    const parts = val.split('.');
    return [Number(parts[0]) || 0, Number(parts[1]) || 0];
  };

  const simResult = selectHardwareProfile({
    name: simGpuName,
    vramMib: simVram,
    computeCap: parseSm(simSm),
  });

  const handleSelectProfile = (key: ProfileKey) => {
    const p = HARDWARE_PROFILES[key];
    const recommendedBatch = key === 'g4_96g' && state.numImages < 30 ? 2 : p.batchSize;
    onChange({
      ...state,
      profileKey: key,
      batchSize: recommendedBatch,
      gradientCheckpointing: p.gradientCheckpointing,
      optimizer: p.optimizer,
      saveEvery: p.saveEvery,
      sampleEvery: p.sampleEvery,
      maxSamplePrompts: p.maxSamplePrompts,
      steps: state.autoSteps ? computeSteps(state.numImages, p.saveEvery) : state.steps,
    });
  };

  const handleCopyYaml = async () => {
    try {
      await navigator.clipboard.writeText(yamlText);
      setCopiedYaml(true);
      setTimeout(() => setCopiedYaml(false), 1800);
    } catch {
      // Clipboard blocked in sandboxed iframe; ignore gracefully
    }
  };

  const updatePrompt = (idx: number, val: string) => {
    const next = [...state.prompts];
    next[idx] = val;
    onChange({ ...state, prompts: next });
  };

  const effectiveSteps = state.autoSteps
    ? computeSteps(state.numImages, state.saveEvery)
    : state.steps;

  return (
    <div className="space-y-8">
      {/* Header summary */}
      <section className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
        <div className="max-w-2xl">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            MOSS-Image-Base · Full-Rank LoKr · Layer 22 Excluded
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100 sm:text-3xl [text-wrap:balance]">
            Hardware Profile &amp; Job Configurator
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            Select a verified Colab GPU tier, saturate the G4 Blackwell 96 GB pipeline without hitting
            24 GB memory-saving bottlenecks, and export a validated <code className="text-xs text-slate-800 dark:text-slate-200">ostris/ai-toolkit</code> YAML.
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-600 dark:text-slate-400 tabular-nums shrink-0">
          <span>{activeProfile.gpuModel}</span>
          <span aria-hidden="true">·</span>
          <span>{activeProfile.ccuPerHour}</span>
          <span aria-hidden="true">·</span>
          <span
            className={
              failCount > 0
                ? 'font-semibold text-red-600 dark:text-red-400'
                : warnCount > 0
                  ? 'font-semibold text-amber-700 dark:text-amber-400'
                  : 'font-semibold text-emerald-700 dark:text-emerald-400'
            }
          >
            {failCount > 0
              ? `${failCount} Blocker`
              : warnCount > 0
                ? `${warnCount} Tuning Warning${warnCount > 1 ? 's' : ''}`
                : 'All Invariants Pass'}
          </span>
        </div>
      </section>

      {/* GPU Profile Selector Grid */}
      <section aria-label="Hardware Profiles">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {(Object.keys(HARDWARE_PROFILES) as ProfileKey[]).map((key) => {
            const p = HARDWARE_PROFILES[key];
            const selected = state.profileKey === key;
            return (
              <button
                key={key}
                type="button"
                onClick={() => handleSelectProfile(key)}
                className={`text-left p-5 rounded-lg border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900 dark:focus-visible:outline-slate-300 ${
                  selected
                    ? 'bg-slate-900 dark:bg-slate-800 text-white dark:text-slate-50 border-slate-900 dark:border-slate-400 dark:ring-1 dark:ring-slate-400/40'
                    : 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 border-slate-200 dark:border-slate-800 hover:border-slate-400 dark:hover:border-slate-600'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold">{p.label}</span>
                  <span
                    className={`font-mono text-xs tabular-nums ${
                      selected ? 'text-slate-300 dark:text-slate-300' : 'text-slate-500 dark:text-slate-400'
                    }`}
                  >
                    {p.vramGb} GB
                  </span>
                </div>
                <p
                  className={`mt-1 text-xs ${
                    selected ? 'text-slate-300 dark:text-slate-300' : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  {p.gpuModel}
                </p>
                <div
                  className={`mt-4 pt-3 border-t flex flex-col gap-1 text-xs font-mono tabular-nums ${
                    selected
                      ? 'border-slate-700 dark:border-slate-700 text-slate-200 dark:text-slate-200'
                      : 'border-slate-100 dark:border-slate-800 text-slate-600 dark:text-slate-400'
                  }`}
                >
                  <div className="flex justify-between">
                    <span>Compute</span>
                    <span>{p.bf16Tflops}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Cost</span>
                    <span>{p.ccuPerHour}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>DiT / TE</span>
                    <span>
                      {p.quantize ? 'convrot8' : 'bf16'} / {p.quantizeTe ? 'convrot8' : 'bf16'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Batch / GC</span>
                    <span>
                      bs={p.batchSize} · {p.gradientCheckpointing ? 'gc:on' : 'gc:off'}
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
        <p className="mt-3 text-xs text-slate-600 dark:text-slate-400">{activeProfile.notes}</p>
      </section>

      {/* Main Split: Controls Left + Live YAML & Audit Right */}
      <section className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-start">
        {/* Left Column: Run & Saturation Settings */}
        <div className="lg:col-span-6 space-y-6">
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-6">
            <div className="flex items-center justify-between border-b border-slate-100 dark:border-slate-800 pb-4">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-slate-700 dark:text-slate-300" />
                <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Training &amp; Saturation Parameters
                </h2>
              </div>
              <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                profile={state.profileKey}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Run Name</span>
                <input
                  type="text"
                  value={state.runName}
                  onChange={(e) => onChange({ ...state, runName: e.target.value })}
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Trigger Word</span>
                <input
                  type="text"
                  value={state.triggerWord}
                  onChange={(e) => onChange({ ...state, triggerWord: e.target.value })}
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Dataset Images ({state.numImages})
                </span>
                <input
                  type="number"
                  min={5}
                  max={200}
                  value={state.numImages}
                  onChange={(e) => {
                    const count = Math.max(1, Number(e.target.value) || 1);
                    onChange({
                      ...state,
                      numImages: count,
                      steps: state.autoSteps
                        ? computeSteps(count, state.saveEvery)
                        : state.steps,
                    });
                  }}
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>

              <div>
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Training Steps</span>
                  <button
                    type="button"
                    onClick={() =>
                      onChange({
                        ...state,
                        autoSteps: !state.autoSteps,
                        steps: computeSteps(state.numImages, state.saveEvery),
                      })
                    }
                    className="text-xs font-medium text-slate-600 dark:text-slate-400 underline hover:text-slate-900 dark:hover:text-slate-100"
                  >
                    {state.autoSteps ? 'Auto (40× imgs)' : 'Manual'}
                  </button>
                </div>
                <input
                  type="number"
                  min={200}
                  max={5000}
                  step={50}
                  disabled={state.autoSteps}
                  value={effectiveSteps}
                  onChange={(e) =>
                    onChange({
                      ...state,
                      autoSteps: false,
                      steps: Math.max(200, Number(e.target.value) || 1000),
                    })
                  }
                  className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm tabular-nums text-slate-900 dark:text-slate-100 disabled:bg-slate-50 dark:disabled:bg-slate-900 disabled:text-slate-500 dark:disabled:text-slate-500 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </div>
            </div>

            {/* G4 Blackwell Compute Saturation Controls */}
            <div className="pt-4 border-t border-slate-100 dark:border-slate-800 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                  Compute Saturation &amp; Sampling Budget
                </h3>
                <span className="text-xs text-slate-500 dark:text-slate-400">
                  {state.profileKey === 'g4_96g'
                    ? 'Tuned for 96 GB Blackwell'
                    : 'Profile defaults active'}
                </span>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <label className="block">
                  <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Batch Size</span>
                  <select
                    value={state.batchSize}
                    onChange={(e) =>
                      onChange({ ...state, batchSize: Number(e.target.value) })
                    }
                    className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                  >
                    {[1, 2, 3, 4, 6, 8].map((b) => (
                      <option key={b} value={b}>
                        {b} {b >= 2 && b <= 4 ? '(G4 sweet spot)' : ''}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Optimizer</span>
                  <select
                    value={state.optimizer}
                    onChange={(e) =>
                      onChange({
                        ...state,
                        optimizer: e.target.value as OptimizerChoice,
                      })
                    }
                    className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                  >
                    <option value="adamw">adamw (FP32 · sm_120 safe)</option>
                    <option value="adamw8bit">adamw8bit (bitsandbytes)</option>
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Learning Rate</span>
                  <input
                    type="number"
                    step={0.00001}
                    value={state.lr}
                    onChange={(e) =>
                      onChange({ ...state, lr: Number(e.target.value) || 0.0001 })
                    }
                    className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                  />
                </label>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <label className="block">
                  <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Save Every</span>
                  <select
                    value={state.saveEvery}
                    onChange={(e) => {
                      const nextSave = Number(e.target.value);
                      onChange({
                        ...state,
                        saveEvery: nextSave,
                        steps: state.autoSteps
                          ? computeSteps(state.numImages, nextSave)
                          : state.steps,
                      });
                    }}
                    className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                  >
                    <option value={200}>200 steps</option>
                    <option value={250}>250 steps</option>
                    <option value={500}>500 steps</option>
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Sample Every</span>
                  <select
                    value={state.sampleEvery}
                    onChange={(e) =>
                      onChange({ ...state, sampleEvery: Number(e.target.value) })
                    }
                    className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                  >
                    <option value={100}>100 steps (high overhead)</option>
                    <option value={200}>200 steps</option>
                    <option value={250}>250 steps (G4 recommended)</option>
                    <option value={500}>500 steps (lowest CCU)</option>
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Sample Prompts</span>
                  <select
                    value={state.maxSamplePrompts}
                    onChange={(e) =>
                      onChange({ ...state, maxSamplePrompts: Number(e.target.value) })
                    }
                    className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-sm tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                  >
                    <option value={1}>1 prompt</option>
                    <option value={2}>2 prompts (G4 recommended)</option>
                    <option value={3}>3 prompts</option>
                    <option value={4}>4 prompts</option>
                  </select>
                </label>
              </div>

              <div className="flex flex-wrap items-center gap-6 pt-1">
                <label className="inline-flex items-center gap-2.5 text-sm text-slate-700 dark:text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={!state.gradientCheckpointing}
                    onChange={(e) =>
                      onChange({ ...state, gradientCheckpointing: !e.target.checked })
                    }
                    className="h-4 w-4 rounded border-slate-300 dark:border-slate-600 accent-slate-900 dark:accent-slate-200 focus:ring-slate-900 dark:focus:ring-slate-400"
                  />
                  <span>
                    Disable gradient checkpointing{' '}
                    <span className="text-xs text-slate-500 dark:text-slate-400">
                      (20–30% faster steps on 96 GB VRAM)
                    </span>
                  </span>
                </label>

                <label className="inline-flex items-center gap-2.5 text-sm text-slate-700 dark:text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={state.useMasks}
                    onChange={(e) => onChange({ ...state, useMasks: e.target.checked })}
                    className="h-4 w-4 rounded border-slate-300 dark:border-slate-600 accent-slate-900 dark:accent-slate-200 focus:ring-slate-900 dark:focus:ring-slate-400"
                  />
                  <span>
                    Enable BiRefNet masked loss{' '}
                    <span className="text-xs text-slate-500 dark:text-slate-400">
                      (mask_min_value: {state.maskMinValue})
                    </span>
                  </span>
                </label>
              </div>
            </div>

            {/* Paths */}
            <div className="pt-4 border-t border-slate-100 dark:border-slate-800 space-y-4">
              <h3 className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                Storage Staging Paths (NVMe vs. Drive)
              </h3>
              <div className="grid grid-cols-1 gap-4">
                <label className="block">
                  <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                    Active Dataset Path (Local NVMe)
                  </span>
                  <input
                    type="text"
                    value={state.datasetDir}
                    onChange={(e) => onChange({ ...state, datasetDir: e.target.value })}
                    className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                  />
                </label>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <label className="block">
                    <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                      Local Output Dir (NVMe)
                    </span>
                    <input
                      type="text"
                      value={state.outputDir}
                      onChange={(e) => onChange({ ...state, outputDir: e.target.value })}
                      className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                    />
                  </label>
                  <label className="block">
                    <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                      Google Drive Sync Target
                    </span>
                    <input
                      type="text"
                      value={state.driveOutDir}
                      onChange={(e) => onChange({ ...state, driveOutDir: e.target.value })}
                      className="mt-1.5 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 font-mono text-xs text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                    />
                  </label>
                </div>
              </div>
            </div>

            {/* Sample prompts */}
            <div className="pt-4 border-t border-slate-100 dark:border-slate-800 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                  Active Sample Prompts ({state.maxSamplePrompts} of {state.prompts.length})
                </h3>
                <span className="text-xs text-slate-500 dark:text-slate-400">Must include [trigger]</span>
              </div>
              <div className="space-y-2">
                {state.prompts.slice(0, state.maxSamplePrompts).map((prompt, idx) => (
                  <input
                    key={idx}
                    type="text"
                    value={prompt}
                    onChange={(e) => updatePrompt(idx, e.target.value)}
                    className="w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-xs text-slate-800 dark:text-slate-200 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                  />
                ))}
              </div>
            </div>
          </div>

          {/* Hardware Guardrail Simulator */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 dark:border-slate-800 pb-3">
              <div className="flex items-center gap-2">
                <Cpu className="w-4 h-4 text-slate-700 dark:text-slate-300" />
                <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  GPU Auto-Detection Guardrail Tester
                </h2>
              </div>
              <span className="text-xs text-slate-500 dark:text-slate-400">Simulates nvidia-smi</span>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {GPU_TEST_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => {
                    setSimGpuName(preset.name);
                    setSimVram(preset.vram);
                    setSimSm(preset.sm);
                  }}
                  className="px-2.5 py-1 text-xs font-medium rounded-md bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                >
                  {preset.label}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">GPU Name</span>
                <input
                  type="text"
                  value={simGpuName}
                  onChange={(e) => setSimGpuName(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">VRAM (MiB)</span>
                <input
                  type="number"
                  value={simVram}
                  onChange={(e) => setSimVram(Number(e.target.value) || 0)}
                  className="mt-1 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">Compute Cap (SM)</span>
                <input
                  type="text"
                  value={simSm}
                  onChange={(e) => setSimSm(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100 focus:border-slate-900 dark:focus:border-slate-400 focus:outline-none"
                />
              </label>
            </div>

            <div
              className={`rounded-md p-3.5 text-xs flex items-start gap-2.5 border ${
                simResult.ok
                  ? 'bg-emerald-50/70 dark:bg-emerald-950/35 border-emerald-200 dark:border-emerald-800/70 text-emerald-950 dark:text-emerald-100'
                  : 'bg-red-50/70 dark:bg-red-950/35 border-red-200 dark:border-red-800/70 text-red-950 dark:text-red-100'
              }`}
            >
              {simResult.ok ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
              ) : (
                <XCircle className="w-4 h-4 text-red-600 dark:text-red-400 shrink-0 mt-0.5" />
              )}
              <div className="space-y-1">
                {simResult.ok ? (
                  <>
                    <p className="font-medium">
                      Accepted — Auto-selected profile{' '}
                      <code className="font-mono font-semibold">{simResult.profile.key}</code> (
                      {simResult.profile.label})
                    </p>
                    <p className="text-emerald-800 dark:text-emerald-300">
                      DiT: {simResult.profile.quantize ? 'convrot8' : 'bf16'} · TE:{' '}
                      {simResult.profile.quantizeTe ? 'convrot8' : 'bf16'} · batch_size:{' '}
                      {simResult.profile.batchSize} · gradient_checkpointing:{' '}
                      {String(simResult.profile.gradientCheckpointing)}
                    </p>
                  </>
                ) : (
                  <p className="font-medium">{simResult.error}</p>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Right Column: Audit Checks & Rendered YAML */}
        <div className="lg:col-span-6 space-y-6">
          {/* Invariant & Bottleneck Audit */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6">
            <div className="flex items-center justify-between border-b border-slate-100 dark:border-slate-800 pb-3 mb-4">
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Invariant &amp; G4 Bottleneck Audit
              </h2>
              <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
                {checks.filter((c) => c.status === 'pass').length}/{checks.length} passed
              </span>
            </div>
            <ul className="divide-y divide-slate-100 dark:divide-slate-800">
              {checks.map((check) => (
                <li key={check.id} className="py-3 first:pt-0 last:pb-0 flex items-start gap-3">
                  {check.status === 'pass' && (
                    <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                  )}
                  {check.status === 'warn' && (
                    <AlertTriangle className="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
                  )}
                  {check.status === 'fail' && (
                    <XCircle className="w-4 h-4 text-red-600 dark:text-red-400 shrink-0 mt-0.5" />
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-medium text-slate-900 dark:text-slate-100">{check.label}</span>
                      <span
                        className={`text-xs font-medium shrink-0 ${
                          check.status === 'pass'
                            ? 'text-emerald-700 dark:text-emerald-400'
                            : check.status === 'warn'
                              ? 'text-amber-700 dark:text-amber-400'
                              : 'text-red-700 dark:text-red-400'
                        }`}
                      >
                        {check.status === 'pass'
                          ? 'Pass'
                          : check.status === 'warn'
                            ? 'Warning'
                            : 'Blocked'}
                      </span>
                    </div>
                    <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-400 leading-relaxed">{check.detail}</p>
                  </div>
                </li>
              ))}
            </ul>
          </div>

          {/* Live Rendered YAML */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/80">
              <div className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400 font-mono">
                <span className="font-semibold text-slate-900 dark:text-slate-100">{state.runName || 'my_char_v1'}/config.yaml</span>
                <span aria-hidden="true">·</span>
                <span className="tabular-nums">{yamlText.split('\n').length} lines</span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopyYaml}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                >
                  {copiedYaml ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy YAML
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={onDownloadYaml}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white dark:text-slate-950 bg-slate-900 dark:bg-slate-100 rounded-md hover:bg-slate-800 dark:hover:bg-white transition-colors whitespace-nowrap shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download
                </button>
              </div>
            </div>
            <pre className="p-5 overflow-x-auto max-h-[540px] text-xs leading-relaxed font-mono text-slate-800 dark:text-slate-200 bg-white dark:bg-slate-950/70">
              {yamlText}
            </pre>
          </div>
        </div>
      </section>

      {/* Model Saturation & CCU Efficiency Matrix */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-100 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              G4 (RTX PRO 6000 Blackwell) Saturation by Model Type
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              When 96 GB / ~960 TFLOPS BF16 (~10–11.5 CCU/hr) beats A100 40 GB (~7.0 CCU/hr)
            </p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 text-xs font-semibold text-slate-600 dark:text-slate-400">
                <th className="py-3 px-6">Model Class</th>
                <th className="py-3 px-4">Architectures</th>
                <th className="py-3 px-4">Saturates G4</th>
                <th className="py-3 px-4">Best CCU Choice</th>
                <th className="py-3 px-6">Guidance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {MODEL_SATURATION_TABLE.map((row) => (
                <tr key={row.category} className="hover:bg-slate-50/50 dark:hover:bg-slate-800/40 transition-colors">
                  <td className="py-3.5 px-6 font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                    {row.category}
                  </td>
                  <td className="py-3.5 px-4 text-xs font-mono text-slate-600 dark:text-slate-400">{row.examples}</td>
                  <td className="py-3.5 px-4 text-xs font-semibold whitespace-nowrap">
                    <span
                      className={
                        row.saturatesG4 === 'No'
                          ? 'text-amber-700 dark:text-amber-400'
                          : 'text-emerald-700 dark:text-emerald-400'
                      }
                    >
                      {row.saturatesG4}
                    </span>
                  </td>
                  <td className="py-3.5 px-4 text-xs font-medium text-slate-800 dark:text-slate-200 whitespace-nowrap">
                    {row.recommendedGpu}
                  </td>
                  <td className="py-3.5 px-6 text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                    {row.tuningNotes}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};

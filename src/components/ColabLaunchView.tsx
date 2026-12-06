import React, { useState } from 'react';
import { Copy, Check, Terminal, BookOpen, CheckSquare } from 'lucide-react';
import { JobFormState, buildCliCommands, HARDWARE_PROFILES } from '../lib/mossConfig';

interface ColabLaunchViewProps {
  state: JobFormState;
}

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
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const { prepCmd, runCmd, agyPrompt } = buildCliCommands(state);
  const profile = HARDWARE_PROFILES[state.profileKey];

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  };

  const cell2VerifySnippet = `# Cell 2 (G4 Blackwell SM 12.0 & CUDA 12.8+ verification)
import torch, subprocess
cap = torch.cuda.get_device_capability()
print(f"GPU: {torch.cuda.get_device_name(0)} | SM: {cap} | CUDA: {torch.version.cuda}")
assert cap >= (8, 0), "MOSS-Image requires Ampere+ (SM >= 8.0)"
if cap >= (12, 0):
    print("Blackwell sm_120 detected: using native PyTorch SDPA + FP32 AdamW (no legacy xformers)")`;

  const blocks = [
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

  return (
    <div className="space-y-8">
      <section className="max-w-2xl">
        <p className="text-xs font-medium text-slate-500">
          colab_launch.ipynb · Deterministic CLI · ComfyUI v0.42.0+ Evaluation
        </p>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900 sm:text-3xl [text-wrap:balance]">
          Colab G4 Launch Commands &amp; Evaluation Protocol
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          Every command below stays synced with your active{' '}
          <span className="font-medium text-slate-900">{profile.label}</span> job configuration. Stage
          datasets on <code className="text-xs text-slate-800">/content/work/</code> NVMe and evaluate
          finished LoKr checkpoints on fused <code className="text-xs text-slate-800">MOSS-Image-SFT</code>.
        </p>
      </section>

      {/* Command Blocks */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {blocks.map((block) => (
          <div
            key={block.id}
            className="bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col"
          >
            <div className="px-5 py-4 border-b border-slate-100 flex items-start justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                  <Terminal className="w-3.5 h-3.5 text-slate-600" />
                  {block.title}
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">{block.subtitle}</p>
              </div>
              <button
                type="button"
                onClick={() => handleCopy(block.id, block.code)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
              >
                {copiedId === block.id ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-600" />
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
            <pre className="p-5 text-xs font-mono leading-relaxed text-slate-800 overflow-x-auto bg-slate-50/40 flex-1">
              {block.code}
            </pre>
          </div>
        ))}
      </section>

      {/* ComfyUI Evaluation + Pre-Flight QA Checklist */}
      <section className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-start">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-100 flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-slate-700" />
            <h2 className="text-base font-semibold text-slate-900">
              ComfyUI v0.42.0+ Evaluation Protocol
            </h2>
          </div>
          <div className="divide-y divide-slate-100">
            {COMFYUI_EVAL_ROWS.map((row) => (
              <div
                key={row.param}
                className="px-6 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 text-sm"
              >
                <span className="font-medium text-slate-700 text-xs">{row.param}</span>
                <span className="font-mono text-xs text-slate-900 sm:text-right">{row.value}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
            <CheckSquare className="w-4 h-4 text-slate-700" />
            <h2 className="text-base font-semibold text-slate-900">Mandatory QA Gates</h2>
          </div>
          <ul className="space-y-3 text-xs leading-relaxed text-slate-600">
            <li>
              <span className="font-semibold text-slate-900">Before Training:</span> Inspect 3 sample{' '}
              <code className="text-slate-800">.txt</code> captions to verify{' '}
              <code className="text-slate-800">[trigger]</code> prefix and variable-only traits. If{' '}
              <code className="text-slate-800">--mask</code> was used, inspect{' '}
              <code className="text-slate-800">/content/work/mask_preview.jpg</code> and drop flagged{' '}
              &lt;15% / &gt;85% masks.
            </li>
            <li>
              <span className="font-semibold text-slate-900">G4 CCU Protection:</span> Confirm dataset
              lives on local NVMe (<code className="text-slate-800">/content/work/dataset</code>),{' '}
              <code className="text-slate-800">quantize: false</code>,{' '}
              <code className="text-slate-800">gradient_checkpointing: false</code>, and{' '}
              <code className="text-slate-800">sample_every: 250</code> with 1–2 prompts.
            </li>
            <li>
              <span className="font-semibold text-slate-900">Mid-Run Check:</span> Review sample grids
              every 250 steps and stop early if facial distortion or overfitting appears.
            </li>
          </ul>
        </div>
      </section>
    </div>
  );
};

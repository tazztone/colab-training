import yaml from 'js-yaml';

export type ProfileKey = 'g4_96g' | 'a100_80g' | 'a100_40g' | 'l4_24g';
export type OptimizerChoice = 'adamw' | 'adamw8bit';
export type ColabGpuTier = 'G4' | 'A100' | 'L4';

export interface HardwareProfile {
  key: ProfileKey;
  label: string;
  gpuModel: string;
  colabGpu: ColabGpuTier;
  vramGb: number;
  bf16Tflops: string;
  ccuPerHour: string;
  quantize: boolean;
  qtype: string;
  quantizeTe: boolean;
  qtypeTe: string;
  lowVram: boolean;
  cacheTextEmbeddings: boolean;
  captionDropoutRate: number;
  batchSize: number;
  gradientCheckpointing: boolean;
  optimizer: OptimizerChoice;
  resolution: [number, number];
  saveEvery: number;
  sampleEvery: number;
  sampleWidth: number;
  sampleHeight: number;
  maxSamplePrompts: number;
  notes: string;
}

export interface JobFormState {
  profileKey: ProfileKey;
  runName: string;
  triggerWord: string;
  numImages: number;
  autoSteps: boolean;
  steps: number;
  batchSize: number;
  gradientCheckpointing: boolean;
  optimizer: OptimizerChoice;
  lr: number;
  saveEvery: number;
  sampleEvery: number;
  maxSamplePrompts: number;
  useMasks: boolean;
  maskMinValue: number;
  datasetDir: string;
  outputDir: string;
  driveOutDir: string;
  prompts: string[];
}

export interface AuditCheck {
  id: string;
  label: string;
  status: 'pass' | 'warn' | 'fail';
  detail: string;
}

export interface ModelSaturationRow {
  category: string;
  examples: string;
  saturatesG4: 'Yes' | 'Partial' | 'No';
  recommendedGpu: string;
  tuningNotes: string;
}

export interface GpuSimInput {
  name: string;
  vramMib: number;
  computeCap: [number, number];
}

export type GpuSimResult =
  | { ok: true; profile: HardwareProfile }
  | { ok: false; error: string };

export type QueueMode = 'train-and-stop' | 'provision-only';
export type FallbackStrategy = 'windowed' | 'strict' | 'cycle';

export interface QueueCliOptions {
  sessionName: string;
  mode: QueueMode;
  fallbackStrategy: FallbackStrategy;
  gpuOrder: string;
  tierWaitMin: number;
  pollMin: number;
  maxPollMin: number;
  maxWaitHours: number;
  driveDatasetZip: string;
  driveCacheDir: string;
  logFile: string;
  webhookMode: 'none' | 'env' | 'flag';
  notifyUrl: string;
}

export interface ColabCliOptions {
  sessionName: string;
  driveDatasetZip: string;
  driveCacheDir: string;
  localZipPath: string;
  localQaDir: string;
  captionModel: string;
  includeCaption: boolean;
  includeMasks: boolean;
}

export interface ColabCliCommands {
  installAuthCmd: string;
  upCmd: string;
  uploadDatasetCmd: string;
  prepCmd: string;
  qaCmd: string;
  dryRunCmd: string;
  trainCmd: string;
  pullSamplesCmd: string;
  stopCmd: string;
  fullRunbook: string;
}

export const DEFAULT_SAMPLE_PROMPTS: string[] = [
  '[trigger], close-up portrait smiling softly in natural window light, candid 85mm photography',
  '[trigger], side profile looking over shoulder in a sunlit cafe, wearing a green knit sweater',
  '[trigger], full body shot walking down a rainy city street at night, dark trench coat, neon reflections',
  '[trigger], waist-up shot outdoors in harsh midday sun, wearing a plain white t-shirt, neutral expression',
];

export const HARDWARE_PROFILES: Record<ProfileKey, HardwareProfile> = {
  g4_96g: {
    key: 'g4_96g',
    label: 'G4 96 GB (Blackwell)',
    gpuModel: 'RTX PRO 6000 Blackwell',
    colabGpu: 'G4',
    vramGb: 96,
    bf16Tflops: '~960 TFLOPS',
    ccuPerHour: '~10.5 CCU/hr',
    quantize: false,
    qtype: 'convrot8',
    quantizeTe: false,
    qtypeTe: 'convrot8',
    lowVram: false,
    cacheTextEmbeddings: false,
    captionDropoutRate: 0.05,
    batchSize: 4,
    gradientCheckpointing: false,
    optimizer: 'adamw',
    resolution: [768, 1024],
    saveEvery: 250,
    sampleEvery: 250,
    sampleWidth: 1024,
    sampleHeight: 1024,
    maxSamplePrompts: 2,
    notes:
      'Recommended for MOSS-Image: unquantized bf16 DiT + Qwen3.5-9B TE, batch_size 2–4, gradient_checkpointing disabled, and native FP32 AdamW + SDPA to avoid sm_120 kernel fallbacks.',
  },
  a100_80g: {
    key: 'a100_80g',
    label: 'A100 80 GB',
    gpuModel: 'NVIDIA A100-SXM4-80GB',
    colabGpu: 'A100',
    vramGb: 80,
    bf16Tflops: '~312 TFLOPS',
    ccuPerHour: '~11.0 CCU/hr',
    quantize: false,
    qtype: 'convrot8',
    quantizeTe: false,
    qtypeTe: 'convrot8',
    lowVram: false,
    cacheTextEmbeddings: false,
    captionDropoutRate: 0.05,
    batchSize: 1,
    gradientCheckpointing: true,
    optimizer: 'adamw8bit',
    resolution: [768, 1024],
    saveEvery: 200,
    sampleEvery: 200,
    sampleWidth: 1024,
    sampleHeight: 1024,
    maxSamplePrompts: 4,
    notes:
      'Full bf16 DiT + Qwen3.5-9B TE with 4 sample prompts at 1024x1024. Solid alternative when G4 capacity is busy.',
  },
  a100_40g: {
    key: 'a100_40g',
    label: 'A100 40 GB',
    gpuModel: 'NVIDIA A100-SXM4-40GB',
    colabGpu: 'A100',
    vramGb: 40,
    bf16Tflops: '~312 TFLOPS',
    ccuPerHour: '~7.0 CCU/hr',
    quantize: false,
    qtype: 'convrot8',
    quantizeTe: true,
    qtypeTe: 'convrot8',
    lowVram: false,
    cacheTextEmbeddings: false,
    captionDropoutRate: 0.05,
    batchSize: 1,
    gradientCheckpointing: true,
    optimizer: 'adamw8bit',
    resolution: [768, 1024],
    saveEvery: 200,
    sampleEvery: 200,
    sampleWidth: 1024,
    sampleHeight: 1024,
    maxSamplePrompts: 4,
    notes:
      'Keeps MOSS-Image DiT in full bf16 while loading pre-quantized convrot8 Qwen3.5-9B text encoder to fit comfortably in 40 GB.',
  },
  l4_24g: {
    key: 'l4_24g',
    label: 'L4 24 GB',
    gpuModel: 'NVIDIA L4',
    colabGpu: 'L4',
    vramGb: 24,
    bf16Tflops: '~121 TFLOPS',
    ccuPerHour: '~4.8 CCU/hr',
    quantize: true,
    qtype: 'convrot8',
    quantizeTe: true,
    qtypeTe: 'convrot8',
    lowVram: true,
    cacheTextEmbeddings: true,
    captionDropoutRate: 0.0,
    batchSize: 1,
    gradientCheckpointing: true,
    optimizer: 'adamw8bit',
    resolution: [512, 768],
    saveEvery: 200,
    sampleEvery: 200,
    sampleWidth: 768,
    sampleHeight: 768,
    maxSamplePrompts: 2,
    notes:
      'Budget tier: uses pre-quantized convrot8 DiT + TE, low_vram offloading, cached text embeddings (caption_dropout_rate forced to 0.0), and [512, 768] buckets.',
  },
};

export const MODEL_SATURATION_TABLE: ModelSaturationRow[] = [
  {
    category: 'Large DiT + LLM TE (MOSS-Image)',
    examples: 'MOSS-Image-Base + Qwen3.5-9B',
    saturatesG4: 'Yes',
    recommendedGpu: 'G4 96 GB',
    tuningNotes:
      'Unquantized bf16 + bs=2–4 + gradient_checkpointing=false eliminates recompute overhead and finishes faster per CCU than A100 40 GB.',
  },
  {
    category: 'High-Res Multi-Bucket LoKr (1024px+)',
    examples: 'FLUX / Qwen-Image / MOSS-Image 1024',
    saturatesG4: 'Yes',
    recommendedGpu: 'G4 96 GB',
    tuningNotes:
      '96 GB headroom allows full activation caching and larger batches without CPU offload stalls; keep sample_every >= 250 with 1–2 prompts.',
  },
  {
    category: 'Video DiT LoRA (14B+)',
    examples: 'Wan 2.1 / HunyuanVideo',
    saturatesG4: 'Yes',
    recommendedGpu: 'G4 96 GB',
    tuningNotes:
      'Memory-bound temporal attention benefits directly from 96 GB VRAM and Blackwell BF16 tensor throughput.',
  },
  {
    category: 'Small SDXL / 512px LoRA',
    examples: 'SDXL / Pony / SD 1.5 (bs=1)',
    saturatesG4: 'No',
    recommendedGpu: 'L4 24 GB / A100 40 GB',
    tuningNotes:
      'Small models at batch_size=1 under-utilize G4 tensor cores; use L4 or A100 40 GB unless raising batch size significantly.',
  },
];

export function computeSteps(
  numImages: number,
  saveEvery = 200,
  minSteps = 1000,
  maxSteps = 2000
): number {
  const safeImages = Math.max(1, Math.floor(numImages));
  const safeSave = Math.max(50, Math.floor(saveEvery));
  const raw = Math.max(minSteps, Math.min(maxSteps, safeImages * 40));
  const rounded = Math.round(raw / safeSave) * safeSave;
  return Math.max(minSteps, Math.min(maxSteps, rounded));
}

export function createInitialJobState(profileKey: ProfileKey = 'g4_96g'): JobFormState {
  const p = HARDWARE_PROFILES[profileKey];
  const defaultImages = 30;
  return {
    profileKey,
    runName: 'my_char_v1',
    triggerWord: 'ohwx',
    numImages: defaultImages,
    autoSteps: true,
    steps: computeSteps(defaultImages, p.saveEvery),
    batchSize: p.batchSize,
    gradientCheckpointing: p.gradientCheckpointing,
    optimizer: p.optimizer,
    lr: 0.0001,
    saveEvery: p.saveEvery,
    sampleEvery: p.sampleEvery,
    maxSamplePrompts: p.maxSamplePrompts,
    useMasks: false,
    maskMinValue: 0.1,
    datasetDir: '/content/work/dataset',
    outputDir: '/content/work/output',
    driveOutDir: '/content/drive/MyDrive/datasets/lora_outputs',
    prompts: [...DEFAULT_SAMPLE_PROMPTS],
  };
}

export function selectHardwareProfile(gpu: GpuSimInput): GpuSimResult {
  const [major, minor] = gpu.computeCap;
  if (major < 8) {
    return {
      ok: false,
      error: `Unsupported GPU ${gpu.name} (SM ${major}.${minor}). MOSS-Image requires native bf16 (Ampere SM >= 8.0: L4, A100, RTX PRO 6000 Blackwell).`,
    };
  }
  if (gpu.vramMib < 20000) {
    return {
      ok: false,
      error: `Insufficient VRAM on ${gpu.name} (${gpu.vramMib} MiB). Minimum 20000 MiB (L4 24 GB).`,
    };
  }
  if (gpu.vramMib >= 90000) {
    return { ok: true, profile: HARDWARE_PROFILES.g4_96g };
  }
  if (gpu.vramMib >= 70000) {
    return { ok: true, profile: HARDWARE_PROFILES.a100_80g };
  }
  if (gpu.vramMib >= 38000) {
    return { ok: true, profile: HARDWARE_PROFILES.a100_40g };
  }
  return { ok: true, profile: HARDWARE_PROFILES.l4_24g };
}

export function auditJobConfiguration(state: JobFormState): AuditCheck[] {
  const profile = HARDWARE_PROFILES[state.profileKey];
  const checks: AuditCheck[] = [];

  checks.push({
    id: 'base-arch',
    label: 'MOSS-Image-Base & Layer 22 Exclusion',
    status: 'pass',
    detail:
      'Locked to OpenMOSS-Team/MOSS-Image-Base (moss_image:base), train_text_encoder: false, uncond_skip_layers: [22], ignore_if_contains: ["layers.22."].',
  });

  const activeOnDrive =
    state.datasetDir.startsWith('/content/drive') || state.outputDir.startsWith('/content/drive');
  checks.push({
    id: 'nvme-staging',
    label: 'Local NVMe Staging (/content/work/)',
    status: activeOnDrive ? 'fail' : 'pass',
    detail: activeOnDrive
      ? 'Active dataset or output path targets /content/drive/ FUSE. Move active training I/O to /content/work/ NVMe to prevent stalls and corruption.'
      : 'Active datasets, latent caches, and checkpoints write to local NVMe while DriveSyncWatcher mirrors safely to Google Drive.',
  });

  const activePrompts = state.prompts.slice(0, state.maxSamplePrompts);
  const missingTriggerPrompt = activePrompts.some((p) => !p.includes('[trigger]'));
  checks.push({
    id: 'trigger-prompts',
    label: '[trigger] Placeholder in Sample Prompts',
    status: missingTriggerPrompt || !state.triggerWord.trim() ? 'fail' : 'pass',
    detail:
      missingTriggerPrompt || !state.triggerWord.trim()
        ? 'Every active sample prompt must include [trigger], and Trigger Word cannot be empty.'
        : `All ${activePrompts.length} active sample prompts contain [trigger] (resolved to "${state.triggerWord}").`,
  });

  if (state.profileKey === 'g4_96g') {
    const suboptimalG4 =
      state.gradientCheckpointing ||
      state.batchSize < 2 ||
      state.optimizer !== 'adamw' ||
      state.sampleEvery < 250 ||
      state.maxSamplePrompts > 2;
    checks.push({
      id: 'g4-saturation',
      label: 'G4 Blackwell (sm_120) Compute Saturation',
      status: suboptimalG4 ? 'warn' : 'pass',
      detail: suboptimalG4
        ? 'For best G4 CCU efficiency: use batch_size 2–4, disable gradient checkpointing, pick FP32 adamw (sm_120 safe), and sample every 250+ steps with 1–2 prompts.'
        : '96 GB Blackwell fully saturated: bf16 DiT+TE, gradient_checkpointing: false, FP32 adamw, and lean sampling cadence.',
    });
  } else {
    checks.push({
      id: 'vram-profile',
      label: `${profile.label} VRAM & Caching Alignment`,
      status: profile.cacheTextEmbeddings && profile.captionDropoutRate !== 0 ? 'fail' : 'pass',
      detail: profile.cacheTextEmbeddings
        ? 'cache_text_embeddings: true matched on train and datasets[0] with caption_dropout_rate: 0.0.'
        : `Configured with ${profile.quantize ? 'convrot8' : 'bf16'} DiT and ${profile.quantizeTe ? 'convrot8' : 'bf16'} Qwen3.5-9B TE.`,
    });
  }

  checks.push({
    id: 'mask-reg',
    label: 'Masked Loss Background Regularization',
    status: state.useMasks && state.maskMinValue < 0.05 ? 'warn' : 'pass',
    detail: state.useMasks
      ? `BiRefNet masks enabled with mask_min_value: ${state.maskMinValue} (retains ${Math.round(state.maskMinValue * 100)}% background gradient).`
      : 'Unmasked full-frame training enabled (recommended unless backgrounds are repetitive).',
  });

  return checks;
}

export function renderMossConfig(state: JobFormState): {
  config: Record<string, unknown>;
  yamlText: string;
} {
  const profile = HARDWARE_PROFILES[state.profileKey];
  const steps = state.autoSteps
    ? computeSteps(state.numImages, state.saveEvery)
    : state.steps;
  const maxStepSaves = Math.max(8, Math.floor(steps / state.saveEvery) + 2);

  const datasetEntry: Record<string, unknown> = {
    folder_path: state.datasetDir || '/content/work/dataset',
    caption_ext: 'txt',
    caption_dropout_rate: profile.captionDropoutRate,
    shuffle_tokens: false,
    cache_latents_to_disk: true,
    cache_text_embeddings: profile.cacheTextEmbeddings,
    resolution: [...profile.resolution],
  };

  if (state.useMasks) {
    datasetEntry.mask_path = '/content/work/masks';
    datasetEntry.mask_min_value = state.maskMinValue;
  }

  const config: Record<string, unknown> = {
    job: 'extension',
    config: {
      name: state.runName || 'my_char_v1',
      process: [
        {
          type: 'diffusion_trainer',
          training_folder: state.outputDir || '/content/work/output',
          device: 'cuda',
          trigger_word: state.triggerWord || 'ohwx',
          performance_log_every: 25,
          network: {
            type: 'lokr',
            lokr_full_rank: true,
            lokr_factor: 8,
            network_kwargs: {
              ignore_if_contains: ['layers.22.'],
            },
          },
          save: {
            dtype: 'bf16',
            save_every: state.saveEvery,
            max_step_saves_to_keep: maxStepSaves,
          },
          datasets: [datasetEntry],
          train: {
            batch_size: state.batchSize,
            steps,
            gradient_accumulation: 1,
            train_unet: true,
            train_text_encoder: false,
            gradient_checkpointing: state.gradientCheckpointing,
            noise_scheduler: 'flowmatch',
            timestep_type: 'sigmoid',
            content_or_style: 'balanced',
            optimizer: state.optimizer,
            lr: state.lr,
            cache_text_embeddings: profile.cacheTextEmbeddings,
            ema_config: {
              use_ema: false,
            },
            dtype: 'bf16',
          },
          model: {
            name_or_path: 'OpenMOSS-Team/MOSS-Image-Base',
            arch: 'moss_image:base',
            quantize: profile.quantize,
            qtype: profile.qtype,
            quantize_te: profile.quantizeTe,
            qtype_te: profile.qtypeTe,
            low_vram: profile.lowVram,
            model_kwargs: {
              uncond_skip_layers: [22],
            },
          },
          sample: {
            sampler: 'flowmatch',
            sample_every: state.sampleEvery,
            width: profile.sampleWidth,
            height: profile.sampleHeight,
            prompts: state.prompts.slice(0, state.maxSamplePrompts),
            neg: 'nsfw, worst quality, bad anatomy, watermark, jpeg artifact',
            seed: 42,
            walk_seed: true,
            guidance_scale: 3.0,
            sample_steps: 30,
          },
        },
      ],
    },
    meta: {
      name: '[name]',
      version: '1.0',
    },
  };

  const yamlText = yaml.dump(config, {
    lineWidth: 120,
    noRefs: true,
    quotingType: '"',
  });

  return { config, yamlText };
}

function shellQuote(value: string): string {
  if (!value) return "''";
  if (/^[a-zA-Z0-9_./:@=-]+$/.test(value)) {
    return value;
  }
  return `'${value.replace(/'/g, "'\\''")}'`;
}

export function buildCliCommands(state: JobFormState): {
  prepCmd: string;
  runCmd: string;
  agyPrompt: string;
} {
  const runName = state.runName.trim() || 'my_char_v1';
  const trigger = state.triggerWord.trim() || 'ohwx';
  const driveOut = state.driveOutDir.trim() || '/content/drive/MyDrive/datasets/lora_outputs';
  const steps = state.autoSteps
    ? computeSteps(state.numImages, state.saveEvery)
    : state.steps;

  const prepLines = [
    'python3 /content/trainer/scripts/prep_dataset.py \\',
    `  --input /content/drive/MyDrive/datasets/${shellQuote(runName)}.zip \\`,
    `  --output-dir ${shellQuote(state.datasetDir || '/content/work/dataset')} \\`,
    '  --caption \\',
    ...(state.useMasks ? ['  --mask \\'] : []),
    `  --drive-cache-dir /content/drive/MyDrive/datasets/${shellQuote(`${runName}_prepped`)}`,
  ];

  const runLines = [
    'python3 /content/trainer/scripts/run_job.py \\',
    `  --run-name ${shellQuote(runName)} \\`,
    `  --trigger ${shellQuote(trigger)} \\`,
    `  --profile ${state.profileKey} \\`,
    `  --dataset-dir ${shellQuote(state.datasetDir || '/content/work/dataset')} \\`,
    `  --output-dir ${shellQuote(state.outputDir || '/content/work/output')} \\`,
    `  --steps ${steps} \\`,
    `  --batch-size ${state.batchSize} \\`,
    `  --optimizer ${state.optimizer} \\`,
    `  --save-every ${state.saveEvery} \\`,
    `  --sample-every ${state.sampleEvery} \\`,
    `  --max-sample-prompts ${state.maxSamplePrompts} \\`,
    ...(state.gradientCheckpointing ? [] : ['  --no-gradient-checkpointing \\']),
    ...(state.useMasks ? [`  --use-masks --mask-min-value ${state.maskMinValue} \\`] : []),
    `  --drive-out-dir ${shellQuote(driveOut)}`,
  ];

  const agyPrompt = `Train a MOSS-Image character LoKr from /content/drive/MyDrive/datasets/${runName}.zip as ${runName} with trigger ${trigger} using profile ${state.profileKey}${state.useMasks ? ' with BiRefNet masks' : ''} and sync checkpoints to ${driveOut}.`;

  return {
    prepCmd: prepLines.join('\n'),
    runCmd: runLines.join('\n'),
    agyPrompt,
  };
}

export function buildColabCliCommands(
  state: JobFormState,
  opts: ColabCliOptions
): ColabCliCommands {
  const profile = HARDWARE_PROFILES[state.profileKey];
  const session = opts.sessionName.trim() || 'moss-lokr';
  const runName = state.runName.trim() || 'my_char_v1';
  const trigger = state.triggerWord.trim() || 'ohwx';
  const driveDatasetZip =
    opts.driveDatasetZip.trim() || `/content/drive/MyDrive/datasets/${runName}.zip`;
  const driveCacheDir =
    opts.driveCacheDir.trim() || `/content/drive/MyDrive/datasets/${runName}_prepped`;
  const driveOut = state.driveOutDir.trim() || '/content/drive/MyDrive/datasets/lora_outputs';
  const localZip = opts.localZipPath.trim() || `./${runName}.zip`;
  const localQaDir = opts.localQaDir.trim() || './qa_review';
  const steps = state.autoSteps
    ? computeSteps(state.numImages, state.saveEvery)
    : state.steps;

  const installAuthCmd = [
    '# One-time local setup (macOS / Linux / WSL)',
    'uv tool install google-colab-cli',
    'colab auth',
    '# Copy .env.example -> .env locally and set HF_TOKEN (+ optional OPENROUTER_API_KEY)',
  ].join('\n');

  const upCmd = [
    'python3 scripts/colab_cli.py up \\',
    `  -s ${shellQuote(session)} \\`,
    `  --gpu ${profile.colabGpu} \\`,
    `  --profile ${state.profileKey} \\`,
    '  --env-file .env',
  ].join('\n');

  const uploadDatasetCmd = [
    '# Optional: skip if you already uploaded your .zip to Google Drive via web/desktop',
    'python3 scripts/colab_cli.py upload-dataset \\',
    `  -s ${shellQuote(session)} \\`,
    `  --local-zip ${shellQuote(localZip)} \\`,
    `  --drive-dest ${shellQuote(driveDatasetZip)}`,
  ].join('\n');

  const prepFlags = [
    'python3 scripts/colab_cli.py prep \\',
    `  -s ${shellQuote(session)} \\`,
    `  --input ${shellQuote(driveDatasetZip)} \\`,
    `  --output-dir ${shellQuote(state.datasetDir || '/content/work/dataset')} \\`,
    ...(opts.includeCaption
      ? [`  --caption --caption-model ${shellQuote(opts.captionModel || 'google/gemini-2.5-flash')} \\`]
      : []),
    ...(opts.includeMasks ? ['  --mask \\'] : []),
    `  --drive-cache-dir ${shellQuote(driveCacheDir)}`,
  ];
  const prepCmd = prepFlags.join('\n');

  const qaCmd = [
    '# Mandatory QA pause: inspect 3 sample .txt captions + local mask_preview.jpg before training',
    'python3 scripts/colab_cli.py qa \\',
    `  -s ${shellQuote(session)} \\`,
    `  --dataset-dir ${shellQuote(state.datasetDir || '/content/work/dataset')} \\`,
    `  --local-qa-dir ${shellQuote(localQaDir)}`,
  ].join('\n');

  const sharedTrainFlags = [
    `  -s ${shellQuote(session)} \\`,
    `  --run-name ${shellQuote(runName)} \\`,
    `  --trigger ${shellQuote(trigger)} \\`,
    `  --profile ${state.profileKey} \\`,
    `  --dataset-dir ${shellQuote(state.datasetDir || '/content/work/dataset')} \\`,
    `  --output-dir ${shellQuote(state.outputDir || '/content/work/output')} \\`,
    `  --steps ${steps} \\`,
    `  --batch-size ${state.batchSize} \\`,
    `  --optimizer ${state.optimizer} \\`,
    `  --save-every ${state.saveEvery} \\`,
    `  --sample-every ${state.sampleEvery} \\`,
    `  --max-sample-prompts ${state.maxSamplePrompts} \\`,
    ...(state.gradientCheckpointing ? [] : ['  --no-gradient-checkpointing \\']),
    ...(state.useMasks ? [`  --use-masks --mask-min-value ${state.maskMinValue} \\`] : []),
    `  --drive-out-dir ${shellQuote(driveOut)}`,
  ];

  const dryRunCmd = [
    'python3 scripts/colab_cli.py train \\',
    ...sharedTrainFlags.slice(0, -1),
    `${sharedTrainFlags[sharedTrainFlags.length - 1]} \\`,
    '  --dry-run',
  ].join('\n');

  const trainCmd = ['python3 scripts/colab_cli.py train \\', ...sharedTrainFlags].join('\n');

  const pullSamplesCmd = [
    '# Inspect mid-run sample grids & tail train.log (stop early if overfitting appears)',
    'python3 scripts/colab_cli.py pull-samples \\',
    `  -s ${shellQuote(session)} \\`,
    `  --run-name ${shellQuote(runName)} \\`,
    `  --local-dir ${shellQuote(localQaDir)}`,
  ].join('\n');

  const stopCmd = [
    '# Release Colab GPU immediately once Drive sync completes to stop CCU billing',
    `python3 scripts/colab_cli.py stop -s ${shellQuote(session)}`,
  ].join('\n');

  const fullRunbook = [
    `# === MOSS-Image LoKr Guided Local CLI Runbook (${profile.label}) ===`,
    '',
    '# 01. Provision Colab GPU, mount Drive, bootstrap trainer + /content/work/.env',
    upCmd,
    '',
    '# 02. Optional: Push local .zip into Google Drive (skip if already in Drive)',
    uploadDatasetCmd,
    '',
    '# 03. Stage dataset on local NVMe, caption/mask, and mirror cache to Drive',
    prepCmd,
    '',
    '# 04. Mandatory QA Gate (review captions + mask_preview.jpg locally before training)',
    qaCmd,
    '',
    '# 05. Dry-run config verification, then launch supervised training',
    dryRunCmd,
    '',
    trainCmd,
    '',
    '# 06. Pull mid-run sample grids and stop the VM when done',
    pullSamplesCmd,
    '',
    stopCmd,
  ].join('\n');

  return {
    installAuthCmd,
    upCmd,
    uploadDatasetCmd,
    prepCmd,
    qaCmd,
    dryRunCmd,
    trainCmd,
    pullSamplesCmd,
    stopCmd,
    fullRunbook,
  };
}

export function buildQueueCliCommand(
  state: JobFormState,
  opts: QueueCliOptions
): string {
  const profile = HARDWARE_PROFILES[state.profileKey];
  const session = opts.sessionName.trim() || 'moss-lokr';
  const runName = state.runName.trim() || 'my_char_v1';
  const trigger = state.triggerWord.trim() || 'ohwx';
  const driveDatasetZip =
    opts.driveDatasetZip.trim() || `/content/drive/MyDrive/datasets/${runName}.zip`;
  const driveCacheDir =
    opts.driveCacheDir.trim() || `/content/drive/MyDrive/datasets/${runName}_prepped`;
  const driveOut = state.driveOutDir.trim() || '/content/drive/MyDrive/datasets/lora_outputs';
  const steps = state.autoSteps
    ? computeSteps(state.numImages, state.saveEvery)
    : state.steps;

  const isStrict = opts.fallbackStrategy === 'strict';
  const gpuOrder = isStrict
    ? profile.colabGpu
    : opts.gpuOrder.trim() || 'G4,A100,L4';
  const pollSec = Math.max(60, Math.round(opts.pollMin * 60));
  const maxPollSec = Math.max(pollSec, Math.round(opts.maxPollMin * 60));
  const maxWaitHours = Math.max(0.5, opts.maxWaitHours);

  const lines: string[] = [];
  if (opts.webhookMode === 'env') {
    lines.push('# Uses COLAB_NOTIFY_WEBHOOK_URL from local .env (ntfy / Discord / Slack)');
  }

  const cmdArgs: string[] = [
    'python3 scripts/colab_cli.py queue',
    `  -s ${shellQuote(session)}`,
    `  --mode ${opts.mode}`,
    `  --gpu-order ${shellQuote(gpuOrder)}`,
    `  --fallback-strategy ${opts.fallbackStrategy}`,
  ];

  if (opts.fallbackStrategy === 'windowed') {
    cmdArgs.push(`  --tier-wait-min ${Math.max(5, Math.round(opts.tierWaitMin))}`);
  }

  cmdArgs.push(
    `  --poll-sec ${pollSec}`,
    `  --max-poll-sec ${maxPollSec}`,
    `  --max-wait-hours ${maxWaitHours}`,
    '  --env-file .env'
  );

  if (opts.logFile.trim()) {
    cmdArgs.push(`  --log-file ${shellQuote(opts.logFile.trim())}`);
  }

  if (opts.webhookMode === 'flag') {
    const url = opts.notifyUrl.trim() || 'https://ntfy.sh/your-private-topic';
    cmdArgs.push(`  --notify-url ${shellQuote(url)}`);
  }

  if (opts.mode === 'train-and-stop') {
    cmdArgs.push(
      `  --run-name ${shellQuote(runName)}`,
      `  --trigger ${shellQuote(trigger)}`,
      `  --profile ${isStrict ? state.profileKey : 'auto'}`,
      `  --input ${shellQuote(driveDatasetZip)}`,
      `  --restore-cache-dir ${shellQuote(driveCacheDir)}`,
      `  --steps ${steps}`
    );

    if (isStrict) {
      cmdArgs.push(
        `  --batch-size ${state.batchSize}`,
        `  --optimizer ${state.optimizer}`,
        `  --save-every ${state.saveEvery}`,
        `  --sample-every ${state.sampleEvery}`,
        `  --max-sample-prompts ${state.maxSamplePrompts}`
      );
      if (!state.gradientCheckpointing) {
        cmdArgs.push('  --no-gradient-checkpointing');
      }
    }

    if (state.useMasks) {
      cmdArgs.push(`  --use-masks --mask-min-value ${state.maskMinValue}`);
    }

    cmdArgs.push(`  --drive-out-dir ${shellQuote(driveOut)}`);
  }

  const formatted = cmdArgs.map((arg, idx) =>
    idx < cmdArgs.length - 1 ? `${arg} \\` : arg
  );

  return [...lines, ...formatted].join('\n');
}


export const SYNC_EXTENSIONS: string[] = [
  '.safetensors',
  '.jpg',
  '.jpeg',
  '.png',
  '.yaml',
  '.yml',
  '.log',
  '.txt',
];

const MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024; // 64 MiB

export interface SafetensorsTensorInfo {
  name: string;
  dtype: string;
  shape: number[];
  offsets: [number, number];
}

export interface SafetensorsValidationResult {
  fileName: string;
  valid: boolean;
  reason: string;
  totalBytes: number;
  headerLength?: number;
  expectedTotalBytes?: number;
  tensorCount?: number;
  metadata?: Record<string, string>;
  tensors?: SafetensorsTensorInfo[];
}

export function validateSafetensorsBuffer(
  buffer: ArrayBuffer,
  fileName: string
): SafetensorsValidationResult {
  const totalBytes = buffer.byteLength;
  if (totalBytes < 8) {
    return {
      fileName,
      valid: false,
      reason: `File is too short (${totalBytes} bytes). Safetensors requires at least an 8-byte uint64 header length prefix.`,
      totalBytes,
    };
  }

  const view = new DataView(buffer);
  const headerLenBig = view.getBigUint64(0, true);
  if (headerLenBig <= 0n || headerLenBig > BigInt(MAX_SAFETENSORS_HEADER_BYTES)) {
    return {
      fileName,
      valid: false,
      reason: `Invalid header byte length (${headerLenBig.toString()}). Must be > 0 and <= 64 MiB.`,
      totalBytes,
    };
  }

  const headerLength = Number(headerLenBig);
  if (8 + headerLength > totalBytes) {
    return {
      fileName,
      valid: false,
      reason: `Header length (${headerLength} bytes) exceeds available file size (${totalBytes} bytes).`,
      totalBytes,
      headerLength,
    };
  }

  const headerBytes = new Uint8Array(buffer, 8, headerLength);
  let parsed: unknown;
  try {
    const rawJson = new TextDecoder('utf-8', { fatal: true }).decode(headerBytes);
    parsed = JSON.parse(rawJson);
  } catch {
    return {
      fileName,
      valid: false,
      reason: 'Header JSON is corrupted or invalid UTF-8.',
      totalBytes,
      headerLength,
    };
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return {
      fileName,
      valid: false,
      reason: 'Parsed safetensors header must be a JSON object.',
      totalBytes,
      headerLength,
    };
  }

  const entries = parsed as Record<string, unknown>;
  let metadata: Record<string, string> | undefined;
  const tensors: SafetensorsTensorInfo[] = [];
  let maxEnd = 0;

  for (const [key, val] of Object.entries(entries)) {
    if (key === '__metadata__') {
      if (val && typeof val === 'object' && !Array.isArray(val)) {
        metadata = Object.fromEntries(
          Object.entries(val as Record<string, unknown>).map(([k, v]) => [k, String(v)])
        );
      }
      continue;
    }

    if (!val || typeof val !== 'object' || Array.isArray(val)) {
      return {
        fileName,
        valid: false,
        reason: `Tensor entry "${key}" is malformed.`,
        totalBytes,
        headerLength,
      };
    }

    const entry = val as Record<string, unknown>;
    const offsets = entry.data_offsets;
    if (
      !Array.isArray(offsets) ||
      offsets.length !== 2 ||
      typeof offsets[0] !== 'number' ||
      typeof offsets[1] !== 'number' ||
      !Number.isInteger(offsets[0]) ||
      !Number.isInteger(offsets[1]) ||
      offsets[0] < 0 ||
      offsets[1] < offsets[0]
    ) {
      return {
        fileName,
        valid: false,
        reason: `Tensor "${key}" has invalid data_offsets.`,
        totalBytes,
        headerLength,
      };
    }

    if (offsets[1] > maxEnd) {
      maxEnd = offsets[1];
    }

    tensors.push({
      name: key,
      dtype: typeof entry.dtype === 'string' ? entry.dtype : 'UNKNOWN',
      shape: Array.isArray(entry.shape)
        ? entry.shape.map((d) => Number(d))
        : [],
      offsets: [offsets[0], offsets[1]],
    });
  }

  const expectedTotalBytes = 8 + headerLength + maxEnd;
  if (totalBytes !== expectedTotalBytes) {
    return {
      fileName,
      valid: false,
      reason: `Exact byte-length mismatch: file has ${totalBytes.toLocaleString()} bytes, but header offsets require ${expectedTotalBytes.toLocaleString()} bytes (likely mid-write or truncated).`,
      totalBytes,
      headerLength,
      expectedTotalBytes,
      tensorCount: tensors.length,
      metadata,
      tensors: tensors.slice(0, 12),
    };
  }

  return {
    fileName,
    valid: true,
    reason:
      'Header uint64 prefix, UTF-8 JSON schema, and exact tensor payload byte range match sync_to_drive.py invariants.',
    totalBytes,
    headerLength,
    expectedTotalBytes,
    tensorCount: tensors.length,
    metadata,
    tensors: tensors.slice(0, 12),
  };
}

export function createFixtureBuffer(
  kind: 'valid' | 'truncated' | 'corrupt_json' | 'empty'
): { name: string; buffer: ArrayBuffer } {
  if (kind === 'empty') {
    return { name: 'empty_checkpoint.safetensors', buffer: new ArrayBuffer(0) };
  }

  if (kind === 'corrupt_json') {
    const bad = new TextEncoder().encode('{bad!');
    const buf = new ArrayBuffer(8 + bad.byteLength);
    new DataView(buf).setBigUint64(0, BigInt(bad.byteLength), true);
    new Uint8Array(buf, 8).set(bad);
    return { name: 'corrupt_header.safetensors', buffer: buf };
  }

  const headerObj = {
    __metadata__: {
      format: 'pt',
      arch: 'moss_image:base',
      adapter: 'lokr_full_rank',
      ignored_layers: 'layers.22.',
    },
    'diffusion_model.layers.0.attn.proj.qkv.lokr_w1': {
      dtype: 'BF16',
      shape: [8, 8],
      data_offsets: [0, 128],
    },
    'diffusion_model.layers.0.attn.proj.qkv.lokr_w2': {
      dtype: 'BF16',
      shape: [16, 16],
      data_offsets: [128, 640],
    },
  };

  const rawHeader = new TextEncoder().encode(JSON.stringify(headerObj));
  const payloadBytes = 640;
  const fullLen = 8 + rawHeader.byteLength + payloadBytes;
  const targetLen = kind === 'truncated' ? fullLen - 32 : fullLen;
  const buf = new ArrayBuffer(targetLen);
  new DataView(buf).setBigUint64(0, BigInt(rawHeader.byteLength), true);
  new Uint8Array(buf, 8, rawHeader.byteLength).set(rawHeader);

  return {
    name:
      kind === 'truncated'
        ? 'my_char_v1_step_000500_partial.safetensors'
        : 'my_char_v1_step_001000.safetensors',
    buffer: buf,
  };
}

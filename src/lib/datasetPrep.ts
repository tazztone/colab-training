import samplePortrait from '../assets/images/sample_char_portrait_1796586104760.jpg';
import sampleCafe from '../assets/images/sample_char_cafe_1796586104786.jpg';
import sampleStreet from '../assets/images/sample_char_street_1796586106732.jpg';
import sampleOutdoor from '../assets/images/sample_char_outdoor_1796586105817.jpg';

export const CAPTION_SYSTEM_PROMPT =
  'You are captioning training images for a character LoRA. ' +
  'Write ONE concise natural-language paragraph starting with `[trigger]`. ' +
  'Describe variable attributes only: pose, facial expression, gaze, clothing, ' +
  'hairstyle if styled differently, camera framing/angle, lighting, and background/setting. ' +
  'Do NOT invent unseen details. Do NOT describe permanent facial bone structure, ' +
  'ethnicity, or eye color so invariant identity binds cleanly to `[trigger]`. ' +
  'Return plain text only (no markdown, no bullet points, no quotes).';

export interface DatasetItem {
  id: string;
  originalName: string;
  sanitizedStem: string;
  ext: '.jpg' | '.png';
  width: number;
  height: number;
  skippedSmall: boolean;
  previewUrl: string;
  caption: string;
  fgRatio: number;
  maskIncluded: boolean;
}

export function isMaskFlagged(
  fgRatio: number,
  minCoverage = 0.15,
  maxCoverage = 0.85
): boolean {
  return fgRatio < minCoverage || fgRatio > maxCoverage;
}

export function normalizeCaption(raw: string): string {
  let text = raw.trim();
  text = text.replace(/^```[a-zA-Z]*\s*|\s*```$/g, '').trim();
  text = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .join(' ')
    .trim()
    .replace(/^["']+|["']+$/g, '');

  if (!text.includes('[trigger]')) {
    text = text ? `[trigger], ${text}` : '[trigger]';
  }
  return text;
}

export const SAMPLE_DATASET_ITEMS: DatasetItem[] = [
  {
    id: 'sample-portrait',
    originalName: 'IMG_0104_window.jpg',
    sanitizedStem: 'char_portrait_01',
    ext: '.jpg',
    width: 1024,
    height: 1280,
    skippedSmall: false,
    previewUrl: samplePortrait,
    caption:
      '[trigger], close-up head-and-shoulders portrait turning slightly toward soft window light, relaxed smile, wearing a charcoal crewneck sweater against a softly blurred neutral interior wall.',
    fgRatio: 0.48,
    maskIncluded: true,
  },
  {
    id: 'sample-cafe',
    originalName: 'IMG_0142_cafe.jpg',
    sanitizedStem: 'char_cafe_02',
    ext: '.jpg',
    width: 1024,
    height: 1024,
    skippedSmall: false,
    previewUrl: sampleCafe,
    caption:
      '[trigger], waist-up candid seated at a sunlit wooden cafe table, glancing off-camera, wearing a green knit sweater with a ceramic coffee cup in the foreground and warm cafe bokeh behind.',
    fgRatio: 0.37,
    maskIncluded: true,
  },
  {
    id: 'sample-street',
    originalName: 'IMG_0189_night_street.png',
    sanitizedStem: 'char_street_03',
    ext: '.png',
    width: 1088,
    height: 1440,
    skippedSmall: false,
    previewUrl: sampleStreet,
    caption:
      'full body stride along a wet city sidewalk at dusk wearing a dark belted trench coat, cool ambient streetlights and blurred storefront reflections in the background.',
    fgRatio: 0.11,
    maskIncluded: true,
  },
  {
    id: 'sample-outdoor',
    originalName: 'IMG_0215_park_sun.jpg',
    sanitizedStem: 'char_outdoor_04',
    ext: '.jpg',
    width: 960,
    height: 1200,
    skippedSmall: false,
    previewUrl: sampleOutdoor,
    caption:
      '[trigger], three-quarter outdoor shot in bright natural daylight, neutral expression looking directly at the lens, wearing a plain white t-shirt with sunlit foliage out of focus behind.',
    fgRatio: 0.44,
    maskIncluded: true,
  },
];

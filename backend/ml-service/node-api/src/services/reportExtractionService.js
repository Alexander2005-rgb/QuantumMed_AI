const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const { PDFParse } = require('pdf-parse');
const logger = require('../utils/logger');
const { WDBC_FEATURE_NAMES } = require('../config/seedData');

/**
 * Default fallback reference values (benign baselines) for WDBC features
 */
const REFERENCE_BENIGN_VALUES = {
  radius1: 13.54, texture1: 14.36, perimeter1: 87.46, area1: 566.3, smoothness1: 0.09779,
  compactness1: 0.08129, concavity1: 0.06664, concave_points1: 0.04781, symmetry1: 0.1885, fractal_dimension1: 0.05766,
  radius2: 0.2699, texture2: 0.7886, perimeter2: 2.058, area2: 23.56, smoothness2: 0.008462,
  compactness2: 0.0146, concavity2: 0.02387, concave_points2: 0.01315, symmetry2: 0.0198, fractal_dimension2: 0.0023,
  radius3: 15.11, texture3: 19.26, perimeter3: 99.7, area3: 711.2, smoothness3: 0.144,
  compactness3: 0.1773, concavity3: 0.239, concave_points3: 0.1288, symmetry3: 0.2977, fractal_dimension3: 0.07259
};

/**
 * Metric metadata and regex dictionaries for nuclear morphometry extraction
 */
const METRIC_PATTERNS = [
  {
    base: 'radius',
    label: 'Radius',
    unit: 'mm',
    regex: /(?:nuclear\s+)?radius(?:_mean|\s+mean|\s+average)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:radius\s+(?:se|error|standard\s+error)|se\s+radius)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+radius|extreme\s+radius|max(?:imum)?\s+radius|radius_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['radius1', 'radius2', 'radius3'],
  },
  {
    base: 'texture',
    label: 'Texture',
    unit: 'gray-scale',
    regex: /(?:nuclear\s+)?texture(?:_mean|\s+mean|\s+sd)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:texture\s+(?:se|error|standard\s+error)|se\s+texture)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+texture|extreme\s+texture|texture_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['texture1', 'texture2', 'texture3'],
  },
  {
    base: 'perimeter',
    label: 'Perimeter',
    unit: 'mm',
    regex: /(?:nuclear\s+)?perimeter(?:_mean|\s+mean)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:perimeter\s+(?:se|error|standard\s+error)|se\s+perimeter)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+perimeter|extreme\s+perimeter|perimeter_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['perimeter1', 'perimeter2', 'perimeter3'],
  },
  {
    base: 'area',
    label: 'Area',
    unit: 'mm²',
    regex: /(?:nuclear\s+)?area(?:_mean|\s+mean)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:area\s+(?:se|error|standard\s+error)|se\s+area)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+area|extreme\s+area|max(?:imum)?\s+area|area_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['area1', 'area2', 'area3'],
  },
  {
    base: 'smoothness',
    label: 'Smoothness',
    unit: 'ratio',
    regex: /smoothness(?:_mean|\s+mean)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:smoothness\s+(?:se|error)|se\s+smoothness)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+smoothness|smoothness_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['smoothness1', 'smoothness2', 'smoothness3'],
  },
  {
    base: 'compactness',
    label: 'Compactness',
    unit: 'ratio',
    regex: /compactness(?:_mean|\s+mean)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:compactness\s+(?:se|error)|se\s+compactness)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+compactness|compactness_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['compactness1', 'compactness2', 'compactness3'],
  },
  {
    base: 'concavity',
    label: 'Concavity',
    unit: 'ratio',
    regex: /concavity(?:_mean|\s+mean)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:concavity\s+(?:se|error)|se\s+concavity)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+concavity|concavity_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['concavity1', 'concavity2', 'concavity3'],
  },
  {
    base: 'concave_points',
    label: 'Concave Points',
    unit: 'ratio',
    regex: /(?:concave\s+points|concave_points|concavity_points)(?:_mean|\s+mean)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:concave\s+points\s+se|se\s+concave\s+points)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+concave\s+points|concave_points_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['concave_points1', 'concave_points2', 'concave_points3'],
  },
  {
    base: 'symmetry',
    label: 'Symmetry',
    unit: 'ratio',
    regex: /symmetry(?:_mean|\s+mean)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:symmetry\s+(?:se|error)|se\s+symmetry)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+symmetry|symmetry_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['symmetry1', 'symmetry2', 'symmetry3'],
  },
  {
    base: 'fractal_dimension',
    label: 'Fractal Dimension',
    unit: 'ratio',
    regex: /(?:fractal\s+dimension|fractal_dimension)(?:_mean|\s+mean)?[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexSE: /(?:fractal\s+dimension\s+se|se\s+fractal)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    regexWorst: /(?:worst\s+fractal|fractal_dimension_worst)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
    keys: ['fractal_dimension1', 'fractal_dimension2', 'fractal_dimension3'],
  },
];

/**
 * Helper to extract plain text from various file formats
 */
async function extractTextFromFile(file) {
  const mime = file.mimetype || '';
  const originalName = file.originalname || '';
  const ext = path.extname(originalName).toLowerCase();
  const buffer = file.buffer || (file.path ? fs.readFileSync(file.path) : Buffer.from(''));

  let rawText = '';

  // 1. Plain text / CSV / JSON / Markdown
  if (
    mime.includes('text') ||
    mime.includes('json') ||
    mime.includes('csv') ||
    ['.txt', '.json', '.csv', '.md', '.log', '.xml'].includes(ext)
  ) {
    rawText = buffer.toString('utf-8');
    return { text: rawText, detectedFormat: 'Electronic Health Record / Lab Text' };
  }

  // 2. PDF Document: Use pdf-parse (pdf.js) for full ToUnicode/CID/FlateDecode support, with zlib fallback
  if (mime.includes('pdf') || ext === '.pdf') {
    let parser = null;
    try {
      parser = new PDFParse({ data: new Uint8Array(buffer) });
      const parsed = await parser.getText();
      if (parsed?.text && parsed.text.trim().length > 0) {
        return {
          text: parsed.text.replace(/\s+/g, ' ').trim(),
          detectedFormat: 'PDF Clinical Document (pdf.js)',
        };
      }
    } catch (pdfErr) {
      logger.warn(`pdf-parse fallback triggered for ${originalName}: ${pdfErr.message}`);
    } finally {
      if (parser && typeof parser.destroy === 'function') {
        try {
          await parser.destroy();
        } catch {
          // ignore cleanup error
        }
      }
    }

    const textChunks = [];

    const decodePdfHex = (hexStr) => {
      const clean = hexStr.replace(/\s+/g, '');
      if (clean.length < 2 || clean.length % 2 !== 0) return '';
      const bytes = Buffer.from(clean, 'hex');
      // UTF-16BE BOM (FE FF)
      if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
        let out = '';
        for (let i = 2; i + 1 < bytes.length; i += 2) {
          out += String.fromCharCode((bytes[i] << 8) | bytes[i + 1]);
        }
        return out;
      }
      return bytes.toString('latin1').replace(/[^\x20-\x7E]/g, ' ');
    };

    const extractPdfOperators = (src) => {
      const found = [];
      let m;
      const tjRegex = /\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*(?:Tj|'|")/g;
      while ((m = tjRegex.exec(src)) !== null) {
        if (m[1]) found.push(m[1]);
      }
      const tjArrayRegex = /\[([^\]]+)\]\s*TJ/g;
      while ((m = tjArrayRegex.exec(src)) !== null) {
        const inner = m[1];
        const innerLit = /\(([^()\\]*(?:\\.[^()\\]*)*)\)/g;
        let im;
        while ((im = innerLit.exec(inner)) !== null) {
          if (im[1]) found.push(im[1]);
        }
        const innerHex = /<([0-9a-fA-F\s]+)>/g;
        while ((im = innerHex.exec(inner)) !== null) {
          const decoded = decodePdfHex(im[1]);
          if (decoded.trim()) found.push(decoded);
        }
      }
      const hexTjRegex = /<([0-9a-fA-F\s]+)>\s*Tj/g;
      while ((m = hexTjRegex.exec(src)) !== null) {
        const decoded = decodePdfHex(m[1]);
        if (decoded.trim()) found.push(decoded);
      }
      return found;
    };

    // Scan binary Buffer for stream ... endstream blocks and inflate FlateDecode streams
    let pos = 0;
    while (pos < buffer.length) {
      const streamStart = buffer.indexOf('stream', pos);
      if (streamStart === -1) break;
      let dataStart = streamStart + 6;
      if (buffer[dataStart] === 0x0d && buffer[dataStart + 1] === 0x0a) dataStart += 2;
      else if (buffer[dataStart] === 0x0a || buffer[dataStart] === 0x0d) dataStart += 1;

      const streamEnd = buffer.indexOf('endstream', dataStart);
      if (streamEnd === -1) break;

      const rawSlice = buffer.subarray(dataStart, streamEnd);
      let decodedStream = null;
      try {
        decodedStream = zlib.inflateSync(rawSlice).toString('latin1');
      } catch {
        try {
          decodedStream = zlib.inflateRawSync(rawSlice).toString('latin1');
        } catch {
          decodedStream = rawSlice.toString('latin1');
        }
      }

      if (decodedStream) {
        const ops = extractPdfOperators(decodedStream);
        if (ops.length > 0) {
          textChunks.push(...ops);
        } else {
          const printable = decodedStream.replace(/[^\x20-\x7E\r\n]/g, ' ').replace(/\s+/g, ' ').trim();
          if (printable.length > 15 && /[a-zA-Z]{3,}/.test(printable)) {
            textChunks.push(printable);
          }
        }
      }
      pos = streamEnd + 9;
    }

    // Also scan top-level uncompressed PDF content
    const topLevelOps = extractPdfOperators(buffer.toString('latin1'));
    if (topLevelOps.length > 0) textChunks.push(...topLevelOps);

    rawText = textChunks
      .join(' ')
      .replace(/\\([()\\])/g, '$1')
      .replace(/\\n/g, '\n')
      .replace(/\s+/g, ' ')
      .trim();

    if (!rawText || rawText.length < 20) {
      rawText = buffer.toString('latin1').replace(/[^\x20-\x7E\r\n]/g, ' ').replace(/\s+/g, ' ').trim();
    }

    return { text: rawText, detectedFormat: 'PDF Clinical Document (FlateDecode + Text)' };
  }

  // 3. Image or MRI / Scanned Clinical Document (PNG, JPG, TIFF, DICOM metadata)
  if (mime.includes('image') || ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.dcm'].includes(ext)) {
    // Read text strings or headers embedded in image/radiology file
    const content = buffer.toString('latin1');
    const printable = content.replace(/[^\x20-\x7E\r\n]/g, ' ');
    rawText = printable.replace(/\s+/g, ' ');

    return {
      text: rawText,
      detectedFormat: ext === '.dcm' ? 'Digital Imaging (DICOM / MRI)' : 'Clinical Image / Scan Document',
    };
  }

  // Default fallback
  rawText = buffer.toString('utf-8');
  return { text: rawText, detectedFormat: 'Electronic Report' };
}

/**
 * Extract clinical metadata (BI-RADS, tumor size, specimen type, laterality)
 */
function extractClinicalMetadata(text) {
  const metadata = {
    birads: null,
    tumorSize: null,
    laterality: null,
    specimenType: null,
    recommendation: null,
  };

  // BI-RADS Category
  const biradsMatch = text.match(/BI-?RADS[\s:–-]+(?:Category\s*)?([0-6][A-C]?)/i);
  if (biradsMatch) {
    metadata.birads = `BI-RADS ${biradsMatch[1].toUpperCase()}`;
  }

  // Tumor / Lesion Dimension
  const sizeMatch = text.match(/(?:lesion|mass|tumor|nodule|size)[\s:–-]+([0-9]+(?:\.[0-9]+)?)\s*(cm|mm)/i);
  if (sizeMatch) {
    metadata.tumorSize = `${sizeMatch[1]} ${sizeMatch[2]}`;
  }

  // Laterality
  if (/left\s+breast/i.test(text)) metadata.laterality = 'Left Breast';
  else if (/right\s+breast/i.test(text)) metadata.laterality = 'Right Breast';
  else if (/bilateral/i.test(text)) metadata.laterality = 'Bilateral';

  // Specimen Type
  if (/fine[- ]needle\s+aspirat/i.test(text) || /FNA/i.test(text)) {
    metadata.specimenType = 'Fine Needle Aspirate (FNA) Cytology';
  } else if (/core\s+needle\s+biopsy/i.test(text)) {
    metadata.specimenType = 'Core Needle Biopsy (CNB)';
  } else if (/magnetic\s+resonance|mri/i.test(text)) {
    metadata.specimenType = 'Dynamic Contrast-Enhanced Breast MRI';
  } else {
    metadata.specimenType = 'Diagnostic Nuclear Morphometry Examination';
  }

  return metadata;
}

/**
 * Main feature extraction engine: Maps unstructured clinical report text to 30 WDBC features
 */
function extractMorphometricsFromText(text) {
  const structured = parseStructuredKeyValues(text);
  const extractedFeatures = {};
  const checkpoints = [];
  let detectedCount = 0;

  // 1. First, search for exact matches for all metric patterns
  METRIC_PATTERNS.forEach((metric) => {
    const [meanKey, seKey, worstKey] = metric.keys;

    // A. Mean measurement
    const meanMatch = text.match(metric.regex);
    let meanVal = null;
    let meanSnippet = null;
    let meanConfidence = 0;

    if (structured[meanKey.toLowerCase()] !== undefined) {
      meanVal = parseFloat(structured[meanKey.toLowerCase()]);
      if (!isNaN(meanVal) && meanVal > 0) {
        meanSnippet = `Structured key "${meanKey}": ${meanVal}`;
        meanConfidence = 0.98;
        detectedCount++;
      }
    } else if (meanMatch) {
      meanVal = parseFloat(meanMatch[1]);
      if (!isNaN(meanVal) && meanVal > 0) {
        meanSnippet = meanMatch[0];
        meanConfidence = 0.95;
        detectedCount++;
      }
    }

    // B. Standard Error (SE) measurement
    const seMatch = text.match(metric.regexSE);
    let seVal = null;
    let seSnippet = null;
    let seConfidence = 0;

    if (structured[seKey.toLowerCase()] !== undefined) {
      seVal = parseFloat(structured[seKey.toLowerCase()]);
      if (!isNaN(seVal) && seVal > 0) {
        seSnippet = `Structured key "${seKey}": ${seVal}`;
        seConfidence = 0.98;
        detectedCount++;
      }
    } else if (seMatch) {
      seVal = parseFloat(seMatch[1]);
      if (!isNaN(seVal) && seVal > 0) {
        seSnippet = seMatch[0];
        seConfidence = 0.92;
        detectedCount++;
      }
    }

    // C. Worst / Extreme measurement
    const worstMatch = text.match(metric.regexWorst);
    let worstVal = null;
    let worstSnippet = null;
    let worstConfidence = 0;

    if (structured[worstKey.toLowerCase()] !== undefined) {
      worstVal = parseFloat(structured[worstKey.toLowerCase()]);
      if (!isNaN(worstVal) && worstVal > 0) {
        worstSnippet = `Structured key "${worstKey}": ${worstVal}`;
        worstConfidence = 0.98;
        detectedCount++;
      }
    } else if (worstMatch) {
      worstVal = parseFloat(worstMatch[1]);
      if (!isNaN(worstVal) && worstVal > 0) {
        worstSnippet = worstMatch[0];
        worstConfidence = 0.92;
        detectedCount++;
      }
    }

    // Proportional estimation if mean is present but SE / Worst are omitted in basic lab report
    if (meanVal !== null) {
      if (seVal === null) {
        // Clinical cytology SE approximation (typically ~2-5% of mean)
        const ratio = REFERENCE_BENIGN_VALUES[seKey] / REFERENCE_BENIGN_VALUES[meanKey];
        seVal = parseFloat((meanVal * ratio).toFixed(4));
        seSnippet = 'Estimated via clinical nuclear variance ratio';
        seConfidence = 0.75;
      }
      if (worstVal === null) {
        // Clinical worst approximation (typically 1.15x - 1.30x mean)
        const ratio = REFERENCE_BENIGN_VALUES[worstKey] / REFERENCE_BENIGN_VALUES[meanKey];
        worstVal = parseFloat((meanVal * ratio).toFixed(4));
        worstSnippet = 'Estimated via extreme perimeter morphology ratio';
        worstConfidence = 0.78;
      }
    } else {
      // Use baseline reference if not explicitly in report
      meanVal = REFERENCE_BENIGN_VALUES[meanKey];
      seVal = REFERENCE_BENIGN_VALUES[seKey];
      worstVal = REFERENCE_BENIGN_VALUES[worstKey];
      meanSnippet = 'Derived from reference morphometric baseline';
      seSnippet = 'Derived from reference morphometric baseline';
      worstSnippet = 'Derived from reference morphometric baseline';
      meanConfidence = 0.50;
      seConfidence = 0.50;
      worstConfidence = 0.50;
    }

    extractedFeatures[meanKey] = meanVal;
    extractedFeatures[seKey] = seVal;
    extractedFeatures[worstKey] = worstVal;

    // Push into checkpoints for visual inspection and toggling
    checkpoints.push(
      {
        key: meanKey,
        name: `Mean ${metric.label}`,
        category: 'Mean Morphometry',
        value: meanVal,
        unit: metric.unit,
        confidence: meanConfidence,
        sourceSnippet: meanSnippet,
        isDetected: meanConfidence > 0.8,
        enabled: true,
      },
      {
        key: seKey,
        name: `SE ${metric.label}`,
        category: 'Standard Error (Variance)',
        value: seVal,
        unit: metric.unit,
        confidence: seConfidence,
        sourceSnippet: seSnippet,
        isDetected: seConfidence > 0.8,
        enabled: true,
      },
      {
        key: worstKey,
        name: `Worst ${metric.label}`,
        category: 'Worst (Extreme Nuclei)',
        value: worstVal,
        unit: metric.unit,
        confidence: worstConfidence,
        sourceSnippet: worstSnippet,
        isDetected: worstConfidence > 0.8,
        enabled: true,
      }
    );
  });

  return {
    extractedFeatures,
    checkpoints,
    detectedCount,
  };
}

/**
 * Parse JSON or CSV (header + value row) if present (case-insensitive)
 */
function parseStructuredKeyValues(text) {
  const map = {};
  const trimmed = text.trim();
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const obj = JSON.parse(trimmed);
      if (obj && typeof obj === 'object' && !Array.isArray(obj)) {
        for (const [k, v] of Object.entries(obj)) {
          map[k.toLowerCase()] = v;
        }
        return map;
      }
    } catch {
      // Fallback to CSV / regex parsing
    }
  }

  // CSV support: header row + first data row
  const lines = trimmed.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length >= 2 && lines[0].includes(',') && lines[1].includes(',')) {
    const headers = lines[0].split(',').map((h) => h.trim().replace(/^["']|["']$/g, '').toLowerCase());
    const values = lines[1].split(',').map((v) => v.trim().replace(/^["']|["']$/g, ''));
    if (headers.length >= 2 && headers.length === values.length) {
      headers.forEach((h, idx) => {
        if (h && values[idx] !== '') {
          map[h] = values[idx];
        }
      });
    }
  }
  return map;
}

const CARDIO_SPEC = [
  {
    key: 'age',
    label: 'Age (days or years)',
    category: 'Personal',
    unit: 'years',
    defaultVal: 50,
    regex: /(?:patient\s+)?age[\s:=]+([0-9]+(?:\.[0-9]+)?)\s*(years?|yrs?|days?)?/i,
    transform: (val, match) => {
      // Cardio model expects age in years (or days if >= 150) — CardioPredictStudio uses years (e.g. 50)
      if (match && match[2] && /day/i.test(match[2])) return Math.round(val / 365.25);
      return val > 150 ? Math.round(val / 365.25) : Math.round(val);
    },
  },
  {
    key: 'gender',
    label: 'Biological Sex (1=Female, 2=Male)',
    category: 'Personal',
    unit: 'code',
    defaultVal: 1,
    regex: /(?:gender|sex)[\s:=]+(female|male|woman|man|[12])/i,
    transform: (raw) => {
      const s = String(raw).toLowerCase();
      if (s === 'male' || s === 'man' || s === '2') return 2;
      return 1;
    },
  },
  {
    key: 'height',
    label: 'Height',
    category: 'Personal',
    unit: 'cm',
    defaultVal: 168,
    regex: /height[\s:=]+([0-9]+(?:\.[0-9]+)?)\s*(?:cm)?/i,
  },
  {
    key: 'weight',
    label: 'Weight',
    category: 'Personal',
    unit: 'kg',
    defaultVal: 70,
    regex: /weight[\s:=]+([0-9]+(?:\.[0-9]+)?)\s*(?:kg)?/i,
  },
  {
    key: 'ap_hi',
    label: 'Systolic BP (ap_hi)',
    category: 'Clinical',
    unit: 'mmHg',
    defaultVal: 120,
    regex: /(?:systolic(?:\s+bp|\s+blood\s+pressure)?|ap_hi|sbp)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
  },
  {
    key: 'ap_lo',
    label: 'Diastolic BP (ap_lo)',
    category: 'Clinical',
    unit: 'mmHg',
    defaultVal: 80,
    regex: /(?:diastolic(?:\s+bp|\s+blood\s+pressure)?|ap_lo|dbp)[\s:=]+([0-9]+(?:\.[0-9]+)?)/i,
  },
  {
    key: 'cholesterol',
    label: 'Cholesterol Level (1-3)',
    category: 'Clinical',
    unit: 'tier',
    defaultVal: 1,
    regex: /(?:total\s+)?cholesterol[\s:=]+([0-9]+(?:\.[0-9]+)?|normal|above\s+normal|well\s+above\s+normal|high|elevated)/i,
    transform: (raw) => {
      const s = String(raw).toLowerCase();
      if (s.includes('well above') || s === '3' || s === 'high') return 3;
      if (s.includes('above normal') || s === '2' || s === 'elevated') return 2;
      if (s === '1' || s === 'normal') return 1;
      const num = parseFloat(s);
      if (!isNaN(num)) {
        if (num <= 3) return Math.max(1, Math.min(3, Math.round(num)));
        if (num >= 240) return 3;
        if (num >= 200) return 2;
        return 1;
      }
      return 1;
    },
  },
  {
    key: 'gluc',
    label: 'Glucose Level (1-3)',
    category: 'Clinical',
    unit: 'tier',
    defaultVal: 1,
    regex: /(?:fasting\s+)?(?:glucose|gluc|blood\s+sugar)[\s:=]+([0-9]+(?:\.[0-9]+)?|normal|above\s+normal|well\s+above\s+normal|high|elevated)/i,
    transform: (raw) => {
      const s = String(raw).toLowerCase();
      if (s.includes('well above') || s === '3' || s === 'high') return 3;
      if (s.includes('above normal') || s === '2' || s === 'elevated') return 2;
      if (s === '1' || s === 'normal') return 1;
      const num = parseFloat(s);
      if (!isNaN(num)) {
        if (num <= 3) return Math.max(1, Math.min(3, Math.round(num)));
        if (num >= 126) return 3;
        if (num >= 100) return 2;
        return 1;
      }
      return 1;
    },
  },
  {
    key: 'smoke',
    label: 'Smoking (0/1)',
    category: 'Lifestyle',
    unit: 'flag',
    defaultVal: 0,
    regex: /(?:smoking|smoker|smoke)[\s:=]+(yes|no|positive|negative|current|never|[01])/i,
    transform: (raw) => (/^(yes|positive|current|1)$/i.test(String(raw)) ? 1 : 0),
  },
  {
    key: 'alco',
    label: 'Alcohol Intake (0/1)',
    category: 'Lifestyle',
    unit: 'flag',
    defaultVal: 0,
    regex: /(?:alcohol(?:\s+intake)?|alco)[\s:=]+(yes|no|positive|negative|moderate|heavy|[01])/i,
    transform: (raw) => (/^(yes|positive|moderate|heavy|1)$/i.test(String(raw)) ? 1 : 0),
  },
  {
    key: 'active',
    label: 'Physical Activity (0/1)',
    category: 'Lifestyle',
    unit: 'flag',
    defaultVal: 1,
    regex: /(?:physical\s+activity|active|exercise)[\s:=]+(yes|no|active|sedentary|[01])/i,
    transform: (raw) => (/^(no|sedentary|0)$/i.test(String(raw)) ? 0 : 1),
  },
];

function extractCardioFromText(text) {
  const structured = parseStructuredKeyValues(text);
  const extractedFeatures = {};
  const checkpoints = [];
  let detectedCount = 0;

  // Also support "BP: 145/92 mmHg" shorthand
  const bpPair = text.match(/(?:bp|blood\s+pressure)[\s:=]+(\d{2,3})\s*\/\s*(\d{2,3})/i);

  for (const spec of CARDIO_SPEC) {
    let val = null;
    let snippet = 'Derived from healthy cardiovascular baseline';
    let confidence = 0.5;
    let isDetected = false;

    if (structured[spec.key.toLowerCase()] !== undefined) {
      const rawVal = structured[spec.key.toLowerCase()];
      val = spec.transform ? spec.transform(rawVal, null) : Number(rawVal);
      snippet = `JSON key "${spec.key}": ${rawVal}`;
      confidence = 0.98;
      isDetected = true;
      detectedCount++;
    } else {
      const match = text.match(spec.regex);
      if (match) {
        const raw = match[1];
        val = spec.transform ? spec.transform(raw, match) : parseFloat(raw);
        if (!isNaN(val)) {
          snippet = match[0];
          confidence = 0.93;
          isDetected = true;
          detectedCount++;
        }
      } else if (bpPair && (spec.key === 'ap_hi' || spec.key === 'ap_lo')) {
        val = parseInt(spec.key === 'ap_hi' ? bpPair[1] : bpPair[2], 10);
        snippet = bpPair[0];
        confidence = 0.92;
        isDetected = true;
        detectedCount++;
      }
    }

    if (val === null || isNaN(val)) {
      val = spec.defaultVal;
    }

    extractedFeatures[spec.key] = val;
    checkpoints.push({
      key: spec.key,
      name: spec.label,
      category: spec.category,
      value: val,
      unit: spec.unit,
      confidence,
      sourceSnippet: snippet,
      isDetected,
      enabled: true,
    });
  }

  return { extractedFeatures, checkpoints, detectedCount, totalFeatures: CARDIO_SPEC.length };
}

const ALZHEIMERS_SPEC = [
  { key: 'Age', label: 'Age', category: 'Demographic', unit: 'years', defaultVal: 68, regex: /(?:patient\s+)?age(?:\s*\([^)]*\))?[\s:=\-]+([0-9]{2})/i },
  {
    key: 'Gender', label: 'Gender (0=M, 1=F)', category: 'Demographic', unit: 'code', defaultVal: 0,
    regex: /(?:gender|sex)(?:\s*\([^)]*\))?[\s:=\-]+(female|male|woman|man|[01])/i,
    transform: (r) => (/^(female|woman|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'Ethnicity', label: 'Ethnicity (0-3)', category: 'Demographic', unit: 'code', defaultVal: 0,
    regex: /ethnicity(?:\s*\([^)]*\))?[\s:=\-]+([0-3])/i,
  },
  {
    key: 'EducationLevel', label: 'Education Level (0-3)', category: 'Demographic', unit: 'code', defaultVal: 2,
    regex: /education(?:\s+level)?(?:\s*\([^)]*\))?[\s:=\-]+([0-3])/i,
  },
  { key: 'BMI', label: 'BMI', category: 'Lifestyle', unit: 'kg/m²', defaultVal: 24.5, regex: /bmi(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  {
    key: 'Smoking', label: 'Smoking (0/1)', category: 'Lifestyle', unit: 'flag', defaultVal: 0,
    regex: /smoking(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|active|former|never|[01])/i,
    transform: (r) => (/^(yes|true|positive|active|1)$/i.test(String(r)) ? 1 : 0),
  },
  { key: 'AlcoholConsumption', label: 'Alcohol Consumption', category: 'Lifestyle', unit: 'units/wk', defaultVal: 3.0, regex: /alcohol(?:\s+consumption)?(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'PhysicalActivity', label: 'Physical Activity', category: 'Lifestyle', unit: 'hrs/wk', defaultVal: 5.0, regex: /physical\s+activity(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'DietQuality', label: 'Diet Quality', category: 'Lifestyle', unit: '0-10', defaultVal: 7.0, regex: /diet\s+quality(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'SleepQuality', label: 'Sleep Quality', category: 'Lifestyle', unit: '4-10', defaultVal: 7.2, regex: /sleep\s+quality(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  {
    key: 'FamilyHistoryAlzheimers', label: "Family History of Alzheimer's", category: 'Medical History', unit: 'flag', defaultVal: 0,
    regex: /family\s+history(?:\s+of\s+alzheimer'?s)?(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'CardiovascularDisease', label: 'Cardiovascular Disease', category: 'Medical History', unit: 'flag', defaultVal: 0,
    regex: /cardiovascular\s+disease(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'Diabetes', label: 'Diabetes', category: 'Medical History', unit: 'flag', defaultVal: 0,
    regex: /diabetes(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'Depression', label: 'Depression', category: 'Medical History', unit: 'flag', defaultVal: 0,
    regex: /depression(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'HeadInjury', label: 'Head Injury', category: 'Medical History', unit: 'flag', defaultVal: 0,
    regex: /head\s+injury(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'Hypertension', label: 'Hypertension', category: 'Medical History', unit: 'flag', defaultVal: 0,
    regex: /hypertension(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|1)$/i.test(String(r)) ? 1 : 0),
  },
  { key: 'SystolicBP', label: 'Systolic BP', category: 'Blood Pressure', unit: 'mmHg', defaultVal: 122, regex: /systolic(?:\s+bp)?(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'DiastolicBP', label: 'Diastolic BP', category: 'Blood Pressure', unit: 'mmHg', defaultVal: 78, regex: /diastolic(?:\s+bp)?(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'CholesterolTotal', label: 'Total Cholesterol', category: 'Lipid Panel', unit: 'mg/dL', defaultVal: 190, regex: /(?:total\s+cholesterol|cholesterol\s+total)(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'CholesterolLDL', label: 'LDL Cholesterol', category: 'Lipid Panel', unit: 'mg/dL', defaultVal: 110, regex: /(?:ldl(?:\s+cholesterol)?|cholesterol\s+ldl)(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'CholesterolHDL', label: 'HDL Cholesterol', category: 'Lipid Panel', unit: 'mg/dL', defaultVal: 58, regex: /(?:hdl(?:\s+cholesterol)?|cholesterol\s+hdl)(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'CholesterolTriglycerides', label: 'Triglycerides', category: 'Lipid Panel', unit: 'mg/dL', defaultVal: 125, regex: /triglycerides(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  // Full-assessment only (10 cognitive/functional/symptom features)
  { key: 'MMSE', label: 'MMSE Score', category: 'Cognitive & Functional', unit: '0-30', defaultVal: 27, fullOnly: true, regex: /(?:mini-?mental\s+state\s+examination\s*\(?mmse\)?|mmse(?:\s+score)?)(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'FunctionalAssessment', label: 'Functional Assessment', category: 'Cognitive & Functional', unit: '0-10', defaultVal: 8.5, fullOnly: true, regex: /functional\s+assessment(?:\s+score)?(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  { key: 'ADL', label: 'Activities of Daily Living (ADL)', category: 'Cognitive & Functional', unit: '0-10', defaultVal: 8.8, fullOnly: true, regex: /(?:activities\s+of\s+daily\s+living\s*\(?adl\)?|\badl(?:\s+score)?)(?:\s*\([^)]*\))?[\s:=\-]+([0-9]+(?:\.[0-9]+)?)/i },
  {
    key: 'MemoryComplaints', label: 'Memory Complaints', category: 'Behavioural & Symptoms', unit: 'flag', defaultVal: 0, fullOnly: true,
    regex: /memory\s+complaints?(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|reported|mild|moderate|severe|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|reported|mild|moderate|severe|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'BehavioralProblems', label: 'Behavioral Problems', category: 'Behavioural & Symptoms', unit: 'flag', defaultVal: 0, fullOnly: true,
    regex: /behavio(?:u)?ral\s+problems?(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|reported|mild|moderate|severe|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|reported|mild|moderate|severe|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'Confusion', label: 'Confusion', category: 'Behavioural & Symptoms', unit: 'flag', defaultVal: 0, fullOnly: true,
    regex: /confusion(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|reported|mild|moderate|severe|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|reported|mild|moderate|severe|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'Disorientation', label: 'Disorientation', category: 'Behavioural & Symptoms', unit: 'flag', defaultVal: 0, fullOnly: true,
    regex: /disorientation(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|reported|mild|moderate|severe|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|reported|mild|moderate|severe|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'PersonalityChanges', label: 'Personality Changes', category: 'Behavioural & Symptoms', unit: 'flag', defaultVal: 0, fullOnly: true,
    regex: /personality\s+changes?(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|reported|mild|moderate|severe|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|reported|mild|moderate|severe|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'DifficultyCompletingTasks', label: 'Difficulty Completing Tasks', category: 'Behavioural & Symptoms', unit: 'flag', defaultVal: 0, fullOnly: true,
    regex: /difficulty\s+completing\s+tasks(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|reported|mild|moderate|severe|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|reported|mild|moderate|severe|1)$/i.test(String(r)) ? 1 : 0),
  },
  {
    key: 'Forgetfulness', label: 'Forgetfulness', category: 'Behavioural & Symptoms', unit: 'flag', defaultVal: 0, fullOnly: true,
    regex: /forgetfulness(?:\s*\([^)]*\))?[\s:=\-]+(yes|no|true|false|positive|negative|present|absent|reported|mild|moderate|severe|[01])/i,
    transform: (r) => (/^(yes|true|positive|present|reported|mild|moderate|severe|1)$/i.test(String(r)) ? 1 : 0),
  },
];

function extractAlzheimersFromText(text, configuration = 'full_assessment') {
  const structured = parseStructuredKeyValues(text);
  const specs = configuration === 'reduced_screening'
    ? ALZHEIMERS_SPEC.filter((s) => !s.fullOnly)
    : ALZHEIMERS_SPEC;

  const extractedFeatures = {};
  const checkpoints = [];
  let detectedCount = 0;

  const bpPair = text.match(/(?:bp|blood\s+pressure)[\s:=]+(\d{2,3})\s*\/\s*(\d{2,3})/i);

  for (const spec of specs) {
    let val = null;
    let snippet = "Derived from Alzheimer's reference baseline";
    let confidence = 0.5;
    let isDetected = false;

    if (structured[spec.key.toLowerCase()] !== undefined) {
      const rawVal = structured[spec.key.toLowerCase()];
      val = spec.transform ? spec.transform(rawVal) : Number(rawVal);
      snippet = `JSON key "${spec.key}": ${rawVal}`;
      confidence = 0.98;
      isDetected = true;
      detectedCount++;
    } else {
      const match = text.match(spec.regex);
      if (match) {
        const raw = match[1];
        val = spec.transform ? spec.transform(raw) : parseFloat(raw);
        if (!isNaN(val)) {
          snippet = match[0];
          confidence = 0.93;
          isDetected = true;
          detectedCount++;
        }
      } else if (bpPair && (spec.key === 'SystolicBP' || spec.key === 'DiastolicBP')) {
        val = parseInt(spec.key === 'SystolicBP' ? bpPair[1] : bpPair[2], 10);
        snippet = bpPair[0];
        confidence = 0.92;
        isDetected = true;
        detectedCount++;
      }
    }

    if (val === null || isNaN(val)) {
      val = spec.defaultVal;
    }

    extractedFeatures[spec.key] = val;
    checkpoints.push({
      key: spec.key,
      name: spec.label,
      category: spec.category,
      value: val,
      unit: spec.unit,
      confidence,
      sourceSnippet: snippet,
      isDetected,
      enabled: true,
    });
  }

  return { extractedFeatures, checkpoints, detectedCount, totalFeatures: specs.length };
}

/**
 * Process an uploaded clinical file for any supported disease module
 */
async function processUploadedReport(file, { disease = 'breast-cancer-wdbc', configuration = 'full_assessment' } = {}) {
  if (!file) {
    const error = new Error('No clinical report file was provided in upload.');
    error.statusCode = 400;
    throw error;
  }

  const { text, detectedFormat } = await extractTextFromFile(file);
  const metadata = extractClinicalMetadata(text);

  let extraction;
  if (disease === 'cardiovascular') {
    extraction = extractCardioFromText(text);
  } else if (disease === 'alzheimers') {
    extraction = extractAlzheimersFromText(text, configuration);
  } else {
    const wdbc = extractMorphometricsFromText(text);
    extraction = { ...wdbc, totalFeatures: WDBC_FEATURE_NAMES.length };
  }

  const summarySnippet = text.trim().slice(0, 350) + (text.length > 350 ? '...' : '');

  logger.info(
    `Report processed [${disease}]: ${file.originalname} | Format: ${detectedFormat} | Features detected: ${extraction.detectedCount}`
  );

  return {
    disease,
    configuration: disease === 'alzheimers' ? configuration : undefined,
    fileName: file.originalname,
    fileSize: file.size,
    detectedFormat,
    summarySnippet,
    clinicalMetadata: metadata,
    extractedFeatures: extraction.extractedFeatures,
    checkpoints: extraction.checkpoints,
    detectedCount: extraction.detectedCount,
    totalFeatures: extraction.totalFeatures,
    extractionTimestamp: new Date().toISOString(),
  };
}

/**
 * Unified single-upload processor: extracts text once and evaluates all 3 disease models simultaneously.
 */
async function processUnifiedReport(file, { configuration = 'full_assessment' } = {}) {
  if (!file) {
    const error = new Error('No clinical report file was provided in upload.');
    error.statusCode = 400;
    throw error;
  }

  const { text, detectedFormat } = await extractTextFromFile(file);
  const metadata = extractClinicalMetadata(text);

  const wdbcRaw = extractMorphometricsFromText(text);
  const wdbc = { ...wdbcRaw, totalFeatures: WDBC_FEATURE_NAMES.length };
  const cardio = extractCardioFromText(text);
  const alzheimers = extractAlzheimersFromText(text, configuration);

  const candidates = [
    { id: 'breast-cancer-wdbc', detected: wdbc.detectedCount, total: wdbc.totalFeatures },
    { id: 'cardiovascular', detected: cardio.detectedCount, total: cardio.totalFeatures },
    { id: 'alzheimers', detected: alzheimers.detectedCount, total: alzheimers.totalFeatures },
  ];

  candidates.sort((a, b) => {
    const ratioDiff = b.detected / Math.max(1, b.total) - a.detected / Math.max(1, a.total);
    return Math.abs(ratioDiff) > 0.001 ? ratioDiff : b.detected - a.detected;
  });

  const recommendedDisease = candidates[0].detected > 0 ? candidates[0].id : 'cardiovascular';
  const summarySnippet = text.trim().slice(0, 350) + (text.length > 350 ? '...' : '');

  logger.info(
    `Unified report processed: ${file.originalname} | WDBC=${wdbc.detectedCount} Cardio=${cardio.detectedCount} Alz=${alzheimers.detectedCount} | Recommended=${recommendedDisease}`
  );

  return {
    fileName: file.originalname,
    fileSize: file.size,
    detectedFormat,
    summarySnippet,
    clinicalMetadata: metadata,
    recommendedDisease,
    configuration,
    modules: {
      'breast-cancer-wdbc': wdbc,
      cardiovascular: cardio,
      alzheimers,
    },
    extractionTimestamp: new Date().toISOString(),
  };
}

/**
 * Batch multi-file processor: parses 1..15 uploaded documents at once, merges all detected clinical text,
 * and evaluates all 3 disease models simultaneously.
 */
async function processBatchReports(files, { disease = 'all', configuration = 'full_assessment' } = {}) {
  if (!files || !Array.isArray(files) || files.length === 0) {
    const error = new Error('Please attach at least one clinical report file.');
    error.statusCode = 400;
    throw error;
  }

  const fileSummaries = [];
  const combinedTexts = [];
  let mergedMetadata = { birads: null, tumorSize: null, laterality: null, specimenType: null, recommendation: null };

  for (const f of files) {
    const { text, detectedFormat } = await extractTextFromFile(f);
    const meta = extractClinicalMetadata(text);
    for (const k of Object.keys(mergedMetadata)) {
      if (!mergedMetadata[k] && meta[k]) mergedMetadata[k] = meta[k];
    }
    combinedTexts.push(text);
    fileSummaries.push({
      fileName: f.originalname,
      fileSize: f.size,
      detectedFormat,
    });
  }

  const mergedText = combinedTexts.join('\n');
  const summarySnippet = mergedText.trim().slice(0, 350) + (mergedText.length > 350 ? '...' : '');

  if (disease && disease !== 'all') {
    let extraction;
    if (disease === 'cardiovascular') {
      extraction = extractCardioFromText(mergedText);
    } else if (disease === 'alzheimers') {
      extraction = extractAlzheimersFromText(mergedText, configuration);
    } else {
      const wdbc = extractMorphometricsFromText(mergedText);
      extraction = { ...wdbc, totalFeatures: WDBC_FEATURE_NAMES.length };
    }
    logger.info(`Batch report processed [${disease}]: ${files.length} files | Detected=${extraction.detectedCount}`);
    return {
      disease,
      configuration: disease === 'alzheimers' ? configuration : undefined,
      fileCount: files.length,
      fileName: files.length === 1 ? files[0].originalname : `${files.length} documents merged`,
      files: fileSummaries,
      detectedFormat: files.length === 1 ? fileSummaries[0].detectedFormat : `Batch (${files.length} Files)`,
      summarySnippet,
      clinicalMetadata: mergedMetadata,
      extractedFeatures: extraction.extractedFeatures,
      checkpoints: extraction.checkpoints,
      detectedCount: extraction.detectedCount,
      totalFeatures: extraction.totalFeatures,
      extractionTimestamp: new Date().toISOString(),
    };
  }

  const wdbcRaw = extractMorphometricsFromText(mergedText);
  const wdbc = { ...wdbcRaw, totalFeatures: WDBC_FEATURE_NAMES.length };
  const cardio = extractCardioFromText(mergedText);
  const alzheimers = extractAlzheimersFromText(mergedText, configuration);

  const candidates = [
    { id: 'breast-cancer-wdbc', detected: wdbc.detectedCount, total: wdbc.totalFeatures },
    { id: 'cardiovascular', detected: cardio.detectedCount, total: cardio.totalFeatures },
    { id: 'alzheimers', detected: alzheimers.detectedCount, total: alzheimers.totalFeatures },
  ];
  candidates.sort((a, b) => {
    const ratioDiff = b.detected / Math.max(1, b.total) - a.detected / Math.max(1, a.total);
    return Math.abs(ratioDiff) > 0.001 ? ratioDiff : b.detected - a.detected;
  });
  const recommendedDisease = candidates[0].detected > 0 ? candidates[0].id : 'cardiovascular';

  logger.info(
    `Unified batch processed (${files.length} files): WDBC=${wdbc.detectedCount} Cardio=${cardio.detectedCount} Alz=${alzheimers.detectedCount} | Recommended=${recommendedDisease}`
  );

  return {
    fileCount: files.length,
    fileName: files.length === 1 ? files[0].originalname : `${files.length} documents merged`,
    files: fileSummaries,
    detectedFormat: files.length === 1 ? fileSummaries[0].detectedFormat : `Batch (${files.length} Files)`,
    summarySnippet,
    clinicalMetadata: mergedMetadata,
    recommendedDisease,
    configuration,
    modules: {
      'breast-cancer-wdbc': wdbc,
      cardiovascular: cardio,
      alzheimers,
    },
    extractionTimestamp: new Date().toISOString(),
  };
}

module.exports = {
  processUploadedReport,
  processUnifiedReport,
  processBatchReports,
  REFERENCE_BENIGN_VALUES,
};

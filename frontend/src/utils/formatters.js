export function formatPct(val) {
  if (val === null || val === undefined || isNaN(val)) return 'N/A';
  return `${(Number(val) * 100).toFixed(2)}%`;
}

export function formatNumber(val, decimals = 4) {
  if (val === null || val === undefined || isNaN(val)) return 'N/A';
  return Number(val).toFixed(decimals);
}

export function getParadigmBadgeColor(paradigm) {
  switch (paradigm?.toLowerCase()) {
    case 'quantum':
      return 'bg-purple-950 text-purple-300 border-purple-800';
    case 'hybrid':
      return 'bg-cyan-950 text-cyan-300 border-cyan-800';
    case 'classical':
    default:
      return 'bg-blue-950 text-blue-300 border-blue-800';
  }
}

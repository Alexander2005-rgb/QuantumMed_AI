import React, { useState } from 'react';
import { ShieldAlert, X } from 'lucide-react';

export default function DisclaimerBanner() {
  const [dismissed, setDismissed] = useState(false);

  if (dismissed) return null;

  return (
    <div className="relative bg-amber-950/35 backdrop-blur-md border-b border-amber-500/20 px-4 py-1.5 text-[11px] text-amber-200/85 flex items-center justify-center gap-2 tracking-wide font-mono">
      <ShieldAlert className="w-3.5 h-3.5 text-amber-400 shrink-0" />
      <span className="text-center leading-snug pr-6 sm:pr-0">
        <strong className="text-amber-300">RESEARCH PLATFORM NOTICE:</strong> Academic ML research &amp; benchmarking platform — not an approved clinical diagnostic system.
      </span>
      <button
        type="button"
        onClick={() => setDismissed(true)}
        aria-label="Dismiss research notice"
        className="absolute right-3 p-1 rounded-md text-amber-300/60 hover:text-amber-200 hover:bg-amber-500/10 transition"
      >
        <X className="w-3.5 h-3.5" />
      </button>
    </div>
  );
}

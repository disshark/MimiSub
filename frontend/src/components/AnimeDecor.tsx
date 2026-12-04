/** Cute anime-styled SVG mascot & subtle Sakura Starlight ambient backdrop. */

interface MascotProps {
  className?: string;
}

/** Kawaii cat-ear headphone anime spirit emblem ("字幕猫猫"). */
export function SakuraCatMascot({ className = "h-10 w-10" }: MascotProps) {
  return (
    <svg
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="as-bg" x1="8" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#ff88c2" />
          <stop offset="55%" stopColor="#c084fc" />
          <stop offset="100%" stopColor="#7dd3fc" />
        </linearGradient>
        <linearGradient id="as-band" x1="12" y1="12" x2="52" y2="30" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#ff6eb4" />
          <stop offset="100%" stopColor="#a78bfa" />
        </linearGradient>
      </defs>

      {/* Soft rounded pastel badge */}
      <rect x="4" y="4" width="56" height="56" rx="18" fill="url(#as-bg)" />
      <rect
        x="4.75"
        y="4.75"
        width="54.5"
        height="54.5"
        rx="17.25"
        stroke="white"
        strokeOpacity="0.35"
        strokeWidth="1.5"
      />

      {/* Headphone arc */}
      <path
        d="M14 35C14 22.8 22 14 32 14C42 14 50 22.8 50 35"
        stroke="url(#as-band)"
        strokeWidth="4"
        strokeLinecap="round"
      />

      {/* Cat ears */}
      <path d="M17 26L19 15L27 22Z" fill="#fff7fb" />
      <path d="M19.5 23.5L20.5 18L24.8 21.8Z" fill="#fda4cf" />
      <path d="M47 26L45 15L37 22Z" fill="#fff7fb" />
      <path d="M44.5 23.5L43.5 18L39.2 21.8Z" fill="#fda4cf" />

      {/* Headphone ear cups */}
      <rect x="10.5" y="30" width="6.5" height="12" rx="3.2" fill="#ff74b8" />
      <rect x="47" y="30" width="6.5" height="12" rx="3.2" fill="#a78bfa" />

      {/* Cute chubby face */}
      <ellipse cx="32" cy="36.5" rx="16.5" ry="14" fill="#fff8fc" />

      {/* Anime sparkly eyes */}
      <ellipse cx="25.5" cy="36" rx="2.7" ry="3.3" fill="#2d1f47" />
      <circle cx="24.6" cy="34.7" r="1.05" fill="#ffffff" />
      <circle cx="26.5" cy="37.3" r="0.55" fill="#fbcfe8" />

      <ellipse cx="38.5" cy="36" rx="2.7" ry="3.3" fill="#2d1f47" />
      <circle cx="37.6" cy="34.7" r="1.05" fill="#ffffff" />
      <circle cx="39.5" cy="37.3" r="0.55" fill="#fbcfe8" />

      {/* Rosy blush */}
      <ellipse cx="20.6" cy="39.8" rx="2.6" ry="1.4" fill="#ff8ec3" fillOpacity="0.55" />
      <ellipse cx="43.4" cy="39.8" rx="2.6" ry="1.4" fill="#ff8ec3" fillOpacity="0.55" />

      {/* Cute cat smile :3 */}
      <path
        d="M29.4 40.3C30.2 41.5 31.3 41.5 32 40.5C32.7 41.5 33.8 41.5 34.6 40.3"
        stroke="#6d3b7d"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* Tiny sakura blossom hairclip */}
      <g transform="translate(42.5 23.5)">
        <circle cx="0" cy="-2.2" r="1.7" fill="#ff9ed0" />
        <circle cx="2.1" cy="-0.6" r="1.7" fill="#ff9ed0" />
        <circle cx="1.3" cy="1.8" r="1.7" fill="#ff9ed0" />
        <circle cx="-1.3" cy="1.8" r="1.7" fill="#ff9ed0" />
        <circle cx="-2.1" cy="-0.6" r="1.7" fill="#ff9ed0" />
        <circle cx="0" cy="0" r="1.1" fill="#fef08a" />
      </g>

      {/* Tiny sparkle star */}
      <path
        d="M12.5 14L13.5 16.5L16 17.5L13.5 18.5L12.5 21L11.5 18.5L9 17.5L11.5 16.5Z"
        fill="#fef08a"
      />
    </svg>
  );
}

const PETALS = [
  { left: "7%", duration: "18s", delay: "0s", size: 10 },
  { left: "23%", duration: "22s", delay: "-6s", size: 8 },
  { left: "48%", duration: "20s", delay: "-11s", size: 11 },
  { left: "71%", duration: "25s", delay: "-3s", size: 9 },
  { left: "89%", duration: "19s", delay: "-14s", size: 10 },
];

const STARS = [
  { left: "5%", top: "18%", delay: "0s", size: 12, color: "#fbcfe8" },
  { left: "93%", top: "24%", delay: "1.4s", size: 14, color: "#ddd6fe" },
  { left: "12%", top: "78%", delay: "2.2s", size: 10, color: "#bae6fd" },
  { left: "88%", top: "82%", delay: "0.7s", size: 12, color: "#fef08a" },
];

/** Pointer-events-none soft drifting sakura petals & twinkling anime stars. */
export function SakuraBackdrop() {
  return (
    <div className="pointer-events-none fixed inset-0 z-0 overflow-hidden" aria-hidden="true">
      {PETALS.map((p, i) => (
        <span
          key={i}
          className="sakura-petal"
          style={{
            left: p.left,
            width: `${p.size}px`,
            height: `${Math.round(p.size * 0.65)}px`,
            animationDuration: p.duration,
            animationDelay: p.delay,
          }}
        />
      ))}
      {STARS.map((s, i) => (
        <svg
          key={i}
          viewBox="0 0 24 24"
          className="anime-twinkle absolute"
          style={{
            left: s.left,
            top: s.top,
            width: `${s.size}px`,
            height: `${s.size}px`,
            animationDelay: s.delay,
          }}
        >
          <path
            d="M12 1L14.5 9.5L23 12L14.5 14.5L12 23L9.5 14.5L1 12L9.5 9.5Z"
            fill={s.color}
          />
        </svg>
      ))}
    </div>
  );
}

import { useId } from "react";

/**
 * The "research constellation" mark: three linked evidence nodes form an A,
 * and the ring on the crossbar is the agent's point of focus.
 */
export default function Logo({ size = 28, className = "" }) {
  const gradient = useId();
  return (
    <svg
      className={`logo ${className}`}
      viewBox="0 0 32 32"
      width={size}
      height={size}
      fill="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={gradient} x1="4" y1="4" x2="28" y2="28" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="var(--logo-a)" />
          <stop offset="1" stopColor="var(--logo-b)" />
        </linearGradient>
      </defs>
      <g stroke={`url(#${gradient})`} strokeWidth="2.4" strokeLinecap="round">
        <path d="M16 5.5 7 26.5M16 5.5l9 21" />
        <path d="M10.4 18.5h2.4M19.2 18.5h2.4" />
        <circle cx="16" cy="18.5" r="3.2" />
      </g>
      <g fill={`url(#${gradient})`}>
        <circle cx="16" cy="5.5" r="3" />
        <circle cx="7" cy="26.5" r="3" />
        <circle cx="25" cy="26.5" r="3" />
        <circle cx="16" cy="18.5" r="1.2" />
      </g>
    </svg>
  );
}

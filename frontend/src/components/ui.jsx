import { AlertTriangle, CheckCircle2, ChevronDown, Info, Loader2, X } from "lucide-react";
import { useState } from "react";
import { formatElapsed } from "../hooks.js";

export function Button({ variant = "secondary", icon: Icon, loading, children, className = "", ...props }) {
  return (
    <button className={`btn btn-${variant} ${className}`} disabled={loading || props.disabled} {...props}>
      {loading ? <Loader2 size={16} className="spin" /> : Icon && <Icon size={16} />}
      {children && <span>{children}</span>}
    </button>
  );
}

export function PageHeader({ icon: Icon, eyebrow, title, description, actions }) {
  return (
    <header className="page-header">
      <div className="page-header-text">
        <div className="eyebrow">
          {Icon && <Icon size={14} />} {eyebrow}
        </div>
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {actions && <div className="page-header-actions">{actions}</div>}
    </header>
  );
}

export function Card({ title, icon: Icon, actions, children, className = "", ...props }) {
  return (
    <section className={`card ${className}`} {...props}>
      {(title || actions) && (
        <div className="card-head">
          {title && (
            <h3>
              {Icon && <Icon size={16} />} {title}
            </h3>
          )}
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

const ALERT_ICONS = { error: AlertTriangle, warning: AlertTriangle, success: CheckCircle2, info: Info };

export function Alert({ tone = "info", children, onClose }) {
  const Icon = ALERT_ICONS[tone];
  return (
    <div className={`alert alert-${tone}`} role={tone === "error" ? "alert" : "status"}>
      <Icon size={18} />
      <div className="alert-body">{children}</div>
      {onClose && (
        <button className="icon-btn" onClick={onClose} aria-label="Dismiss">
          <X size={16} />
        </button>
      )}
    </div>
  );
}

/** A visible progress state for requests that can take several minutes. */
export function Working({ label, elapsed, onCancel }) {
  return (
    <div className="working">
      <div className="working-orb">
        <span />
        <span />
        <span />
      </div>
      <div className="working-text">
        <strong>{label}</strong>
        <span>{formatElapsed(elapsed)} elapsed</span>
      </div>
      {onCancel && (
        <Button variant="ghost" icon={X} onClick={onCancel}>
          Cancel
        </Button>
      )}
      <div className="working-bar" />
    </div>
  );
}

export function Collapsible({ title, icon: Icon, badge, defaultOpen = false, children }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={`collapsible ${open ? "open" : ""}`}>
      <button type="button" className="collapsible-head" onClick={() => setOpen(!open)} aria-expanded={open}>
        {Icon && <Icon size={16} />}
        <span>{title}</span>
        {badge !== undefined && <span className="badge">{badge}</span>}
        <ChevronDown size={16} className="chevron" />
      </button>
      {open && <div className="collapsible-body">{children}</div>}
    </div>
  );
}

export function Segmented({ options, value, onChange }) {
  return (
    <div className="segmented" role="tablist">
      {options.map(({ value: optionValue, label, icon: Icon }) => (
        <button
          key={optionValue}
          role="tab"
          aria-selected={value === optionValue}
          className={value === optionValue ? "active" : ""}
          onClick={() => onChange(optionValue)}
        >
          {Icon && <Icon size={15} />}
          {label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label, description, icon: Icon }) {
  return (
    <label className={`toggle ${checked ? "on" : ""}`}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {Icon && (
        <span className="toggle-icon">
          <Icon size={18} />
        </span>
      )}
      <span className="toggle-text">
        <strong>{label}</strong>
        {description && <small>{description}</small>}
      </span>
      <span className="switch" aria-hidden="true" />
    </label>
  );
}

export function Slider({ label, value, min, max, onChange, hint }) {
  const percent = ((value - min) / (max - min)) * 100;
  return (
    <label className="slider">
      <span className="slider-top">
        <span>{label}</span>
        <output>{value}</output>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        value={value}
        style={{ "--fill": `${percent}%` }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {hint && <small>{hint}</small>}
    </label>
  );
}

export function EmptyState({ icon: Icon, title, children }) {
  return (
    <div className="empty-state">
      <div className="empty-icon">
        <Icon size={26} />
      </div>
      <h3>{title}</h3>
      {children && <p>{children}</p>}
    </div>
  );
}

export function Stat({ label, value }) {
  return (
    <div className="stat">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

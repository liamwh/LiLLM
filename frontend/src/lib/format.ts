/**
 * Display formatting with explicit units. Money is integer micro-euros on the wire
 * and is formatted with integer arithmetic so no rounding error is introduced.
 */

const MICRO = 1_000_000;

/** `12_000_000` → `EUR 12.00`; `1_234` → `EUR 0.001234`. Cents are kept, micro-euros only when present. */
export const eur = (micro: number): string => {
	const sign = micro < 0 ? '−' : '';
	const abs = Math.abs(micro);
	const whole = Math.trunc(abs / MICRO);
	const fraction = String(abs % MICRO).padStart(6, '0');
	const shown = fraction.endsWith('0000') ? fraction.slice(0, 2) : fraction;
	return `${sign}EUR ${whole.toLocaleString('en-GB')}.${shown}`;
};

/** Tariff in micro-euros per kWh → `EUR 0.60/kWh`. */
export const tariff = (microPerKwh: number): string => `${eur(microPerKwh)}/kWh`;

const integer = new Intl.NumberFormat('en-GB', { maximumFractionDigits: 0 });

export const count = (value: number): string => integer.format(value);

/** Significant-digit formatting for measured floating point readings. */
export const real = (value: number, digits = 4): string =>
	Number.isInteger(value) && Math.abs(value) < 1e6
		? String(value)
		: Math.abs(value) >= 1e5 || (Math.abs(value) < 1e-3 && value !== 0)
			? value.toExponential(digits - 1)
			: value.toPrecision(digits).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');

export const bytes = (value: number): string => {
	const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
	let scaled = value;
	let unit = 0;
	while (scaled >= 1024 && unit < units.length - 1) {
		scaled /= 1024;
		unit += 1;
	}
	return unit === 0 ? `${value} B` : `${scaled.toFixed(scaled >= 100 ? 0 : scaled >= 10 ? 1 : 2)} ${units[unit]}`;
};

export const millis = (ms: number): string => {
	if (ms < 1000) return `${ms} ms`;
	const seconds = ms / 1000;
	if (seconds < 120) return `${seconds.toFixed(seconds < 10 ? 2 : 1)} s`;
	const minutes = Math.floor(seconds / 60);
	if (minutes < 120) return `${minutes} min ${Math.round(seconds % 60)} s`;
	return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
};

export const joules = (value: number): string =>
	value >= 3_600_000 ? `${(value / 3_600_000).toFixed(3)} kWh` : value >= 1000 ? `${(value / 1000).toFixed(2)} kJ` : `${value} J`;

export const watts = (milliwatts: number): string => `${(milliwatts / 1000).toFixed(1)} W`;

export const shortId = (id: string): string => id.slice(0, 8);

const dateTime = new Intl.DateTimeFormat('en-GB', {
	dateStyle: 'medium',
	timeStyle: 'medium',
	timeZone: 'UTC'
});

/** Timestamps are displayed in UTC, as stored, with the zone stated. */
export const utc = (iso: string): string => `${dateTime.format(new Date(iso))} UTC`;

export const age = (iso: string, now: number): string => {
	const seconds = Math.max(0, Math.round((now - Date.parse(iso)) / 1000));
	if (seconds < 60) return `${seconds} s ago`;
	if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
	if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
	return `${Math.floor(seconds / 86400)} d ago`;
};

export const label = (snake: string): string => snake.replaceAll('_', ' ');

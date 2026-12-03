/**
 * Byte-level token rendering. A BPE token is a byte string that need not be valid
 * UTF-8 on its own (a multibyte character can span tokens), so bytes that do not
 * form complete characters are shown as hex rather than replacement characters.
 */
const decoder = new TextDecoder('utf-8');

export interface TokenText {
	/** Printable form with visible whitespace, or `⟨hex⟩` for partial characters. */
	readonly text: string;
	/** All bytes formed complete UTF-8 characters. */
	readonly utf8: boolean;
	readonly hex: string;
}

const visible = (text: string) =>
	text.replaceAll(' ', '␠').replaceAll('\n', '↵').replaceAll('\t', '⇥').replaceAll('\r', '␍');

/** Structural UTF-8 validation (RFC 3629): rejects truncated, overlong and surrogate forms. */
export const isValidUtf8 = (bytes: Uint8Array): boolean => {
	let index = 0;
	while (index < bytes.length) {
		const lead = bytes[index] ?? 0;
		const width =
			lead < 0x80 ? 1 : lead >= 0xc2 && lead <= 0xdf ? 2 : lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xf0 && lead <= 0xf4 ? 4 : 0;
		if (width === 0 || index + width > bytes.length) return false;
		for (let offset = 1; offset < width; offset += 1) {
			if (((bytes[index + offset] ?? 0) & 0xc0) !== 0x80) return false;
		}
		const second = bytes[index + 1] ?? 0;
		if ((lead === 0xe0 && second < 0xa0) || (lead === 0xed && second > 0x9f)) return false;
		if ((lead === 0xf0 && second < 0x90) || (lead === 0xf4 && second > 0x8f)) return false;
		index += width;
	}
	return true;
};

export const tokenText = (bytes: readonly number[]): TokenText => {
	const array = Uint8Array.from(bytes);
	const hex = [...array].map((byte) => byte.toString(16).padStart(2, '0')).join(' ');
	return isValidUtf8(array)
		? { text: visible(decoder.decode(array)), utf8: true, hex }
		: { text: `⟨${hex}⟩`, utf8: false, hex };
};

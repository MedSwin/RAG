// One drawn icon set: 24px grid, one stroke weight. Icons are decoration; the control or text
// beside them carries the name.

const PATHS = {
  logo: "M12 3l7 3v5.5c0 4.4-3 7.7-7 9.5-4-1.8-7-5.1-7-9.5V6z M7.5 12h2.2l1.4-3 2 6 1.3-3h2.1",
  user: "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8z M4.5 20c1.2-3.6 4-5.4 7.5-5.4s6.3 1.8 7.5 5.4",
  key: "M9 15.5a4.5 4.5 0 1 0 0-9 4.5 4.5 0 0 0 0 9z M13.5 11H21 M18 11v3 M21 11v2.5",
  signOut: "M10 4H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h4 M14 8l4 4-4 4 M18 12H9",
  newChat: "M11 5H6a2 2 0 0 0-2 2v11a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-5 M17.5 3.5a2.1 2.1 0 0 1 3 3L12 15l-4 1 1-4z",
  send: "M12 20V5 M5.5 11L12 4.5 18.5 11",
  stop: "M7 7h10v10H7z",
  compare: "M4 4h16v16H4z M9.33 4v16 M14.66 4v16",
  layers: "M12 3l9 5-9 5-9-5z M3 13l9 5 9-5",
  filter: "M4 5h16l-6 7v6l-4 2v-8z",
  bolt: "M13 3L5 13.5h6L10.5 21 19 10.5h-6z",
  copy: "M9 9h11v11H9z M15 9V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h4",
  check: "M5 12.5l4.5 4.5L19 7.5",
  thumbUp: "M7 11v9H4v-9z M7 11l4-7c1.6 0 2.5 1.1 2.2 2.6L12.6 10h5.6a1.8 1.8 0 0 1 1.8 2.2l-1.4 6.3a2 2 0 0 1-2 1.5H7",
  thumbDown: "M17 13V4h3v9z M17 13l-4 7c-1.6 0-2.5-1.1-2.2-2.6L11.4 14H5.8A1.8 1.8 0 0 1 4 11.8l1.4-6.3a2 2 0 0 1 2-1.5H17",
  retry: "M19.5 12a7.5 7.5 0 1 1-2.2-5.3 M19.5 4v4h-4",
  pencil: "M16 4.5a2.1 2.1 0 0 1 3 3L8 18.500l-4 1 1-4z M14 6.500l3 3",
  swap: "M4 8h14 M15 4.5L18.5 8 15 11.5 M20 16H6 M9 12.5L5.5 16 9 19.5",
  close: "M6 6l12 12 M18 6L6 18",
  arrowDown: "M12 4v15 M5.5 13l6.5 6.5 6.5-6.5",
  warning: "M12 4l9 16H3z M12 10v4.500 M12 17.3v.2",
  alert: "M8.3 3h7.4L21 8.3v7.4L15.7 21H8.3L3 15.7V8.3z M12 7.5v5.500 M12 16.3v.2",
  info: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z M12 11v5 M12 7.800v.2",
  shieldCheck: "M12 3l7 3v5.5c0 4.4-3 7.7-7 9.5-4-1.8-7-5.1-7-9.5V6z M8.5 12l2.5 2.5 4.5-5",
  shieldOff: "M12 3l7 3v5.5c0 4.4-3 7.7-7 9.5-4-1.8-7-5.1-7-9.5V6z M9 9l6 6 M15 9l-6 6",
  shieldQuestion: "M12 3l7 3v5.5c0 4.4-3 7.7-7 9.5-4-1.8-7-5.1-7-9.5V6z M9.8 9.5a2.3 2.3 0 1 1 3.2 2.1c-.6.3-1 .8-1 1.4v.3 M12 16.3v.2",
  book: "M4 5.500C6.5 4 9.5 4 12 6c2.5-2 5.5-2 8-.500V19c-2.5-1.3-5.5-1.3-8 .7-2.5-2-5.5-2-8-.700z M12 6v13.500",
  chart: "M6 3h9l4 4v14H6z M15 3v4h4 M12.5 10.500v6 M9.5 13.500h6",
  flask: "M9 3h6 M10 3v6l-5 9.500A1.7 1.7 0 0 0 6.500 21h11a1.7 1.7 0 0 0 1.500-2.500L14 9V3 M7.500 15h9",
  pill: "M10.2 20a4.4 4.4 0 0 1-6.2-6.2L13.8 4A4.4 4.4 0 0 1 20 10.2z M9 9l6 6",
  file: "M6 3h9l4 4v14H6z M15 3v4h4 M9 12h7 M9 16h7",
  search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14z M16 16l4.500 4.500",
  question: "M4 5h16v11H10l-5 4v-4H4z M8.500 9h7 M8.500 12h4",
  scale: "M12 4v16 M7 20h10 M5 7h14 M5 7l-2.500 6a3 3 0 0 0 5 0z M19 7l-2.500 6a3 3 0 0 0 5 0z",
  split: "M4 6h4l8 12h4 M4 18h4l2.500-3.700 M13.500 9.700L16 6h4 M17.500 3.500L20 6l-2.500 2.500 M17.500 15.500L20 18l-2.500 2.500",
  gap: "M10 3.2a9 9 0 0 1 4 0 M18 5.500a9 9 0 0 1 2.500 3.500 M20.800 13a9 9 0 0 1-1.500 4 M16 20a9 9 0 0 1-4 1 M8 20a9 9 0 0 1-3.300-2.800 M3.200 14a9 9 0 0 1 0-4 M4.700 6.800A9 9 0 0 1 8 4",
  table: "M4 5h16v14H4z M4 10h16 M4 14.500h16 M10 5v14",
  quote: "M5 17c2.500-1 4-3 4-6H5V7h6v4 M13 17c2.500-1 4-3 4-6h-4V7h6v4",
  history: "M4.500 12a7.500 7.500 0 1 0 2.2-5.3L4.500 9 M4.500 4.500V9H9 M12 8v4.500l3 2",
  gauge: "M4 18a9 9 0 1 1 16 0 M12 15l4-5",
  code: "M8 7l-5 5 5 5 M16 7l5 5-5 5",
  chevron: "M8 5l7 7-7 7",
};

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 20 }: { name: IconName; size?: number }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill={name === "stop" ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      <path d={PATHS[name]} />
    </svg>
  );
}

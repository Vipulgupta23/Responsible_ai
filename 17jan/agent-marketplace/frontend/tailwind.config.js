/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          950: "#07131a",
          900: "#0f1e26",
          800: "#17313b",
        },
        mist: "#edf6f7",
        seafoam: "#7de2d1",
        coral: "#ff8a65",
        sand: "#f6d7a7",
      },
      fontFamily: {
        display: ["Space Grotesk", "ui-sans-serif", "system-ui"],
        body: ["IBM Plex Sans", "ui-sans-serif", "system-ui"],
        mono: ["IBM Plex Mono", "ui-monospace", "SFMono-Regular"],
      },
      boxShadow: {
        card: "0 18px 40px rgba(7, 19, 26, 0.18)",
      },
      backgroundImage: {
        mesh:
          "radial-gradient(circle at top left, rgba(125,226,209,0.18), transparent 38%), radial-gradient(circle at top right, rgba(255,138,101,0.18), transparent 42%), linear-gradient(180deg, rgba(15,30,38,0.95), rgba(7,19,26,1))",
      },
    },
  },
  plugins: [],
};

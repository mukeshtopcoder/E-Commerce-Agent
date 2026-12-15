/// <reference types="vite/client" />
// Declares what Vite adds to the module graph: the CSS side-effect import in
// main.tsx, the SVG and image imports, and import.meta.env. Without it
// TypeScript sees `import "./index.css"` as a module that does not exist.

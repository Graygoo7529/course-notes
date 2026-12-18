// A data URL also works when the studio is opened directly via file://.
const sampleURL = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(`
<svg xmlns="http://www.w3.org/2000/svg" width="384" height="480" viewBox="0 0 384 480">
  <defs>
    <linearGradient id="sky" x2=".8" y2="1">
      <stop stop-color="#98d8dd"/><stop offset="1" stop-color="#477b99"/>
    </linearGradient>
    <linearGradient id="face" x2=".9" y2=".36">
      <stop stop-color="#cf8068"/><stop offset=".52" stop-color="#ffdbad"/>
      <stop offset=".88" stop-color="#f6bb91"/><stop offset="1" stop-color="#dd8c72"/>
    </linearGradient>
    <linearGradient id="hair" x2=".35" y2="1">
      <stop stop-color="#36445d"/><stop offset=".6" stop-color="#182237"/><stop offset="1" stop-color="#433548"/>
    </linearGradient>
    <g id="eye">
      <path d="M-31 0Q-10-22 24-2Q7 12-17 5Z" fill="#ffefd3"/>
      <ellipse cx="-3" cy="-3" rx="10" ry="10" fill="#584239"/>
      <circle cx="-3" cy="-4" r="7" fill="#1d1d2d"/>
      <circle cx="0" cy="-7" r="3" fill="white"/>
      <path d="M-36-7L-27-5Q0-25 25-1Q-2-15-25 0Z" fill="#201d2a"/>
      <path d="M-23 4Q0 16 16 4" fill="none" stroke="#99524c" stroke-width="1.7"/>
      <path d="M-34-26Q-13-47 24-29L23-22Q-9-37-34-26" fill="#362631"/>
    </g>
  </defs>
  <path fill="url(#sky)" d="M0 0h384v480H0z"/>
  <circle cx="208" cy="209" r="154" fill="#ffdb86"/>
  <path fill="url(#hair)" d="M168 57C290 14 351 136 325 265Q310 334 340 363Q230 422 50 351C74 294 32 217 64 133Q94 57 168 57"/>
  <path fill="#b65d4b" d="M135 275L124 401L261 399L245 287Z"/>
  <path fill="#f7bc91" d="M149 327Q186 358 248 313L254 377L203 429L145 391Z"/>
  <path fill="#e44c2e" d="M124 352L7 396L-20 480H404L367 401L252 354L205 425Z"/>
  <path fill="#ffedce" d="M132 345L204 416L254 346L288 370L254 446L205 422L157 445L91 366Z"/>
  <path fill="#4b2330" d="M71 380L96 368L136 454L115 424L92 437ZM283 372L313 384L304 438L275 428L245 467Z"/>
  <path fill="#cf7c5c" d="M99 221C54 183 62 266 104 279L283 270C338 242 323 182 288 221Z"/>
  <path fill="url(#face)" d="M101 149Q181 53 283 146Q302 195 272 278Q246 328 201 338Q164 338 117 282Q95 244 101 149"/>
  <path fill="#bc604b" opacity=".54" d="M102 175Q162 113 232 107Q149 138 132 183Q110 213 124 270Q133 306 176 333Q95 295 102 175"/>
  <path fill="url(#hair)" d="M210 73Q120 53 83 138Q68 185 105 237Q105 158 204 114Q217 159 299 194Q311 75 210 73"/>
  <path d="M203 99Q132 168 78 153M193 97Q128 93 94 140M217 103Q241 156 294 167M99 196Q80 250 112 329" stroke="#76819a" stroke-width="3" fill="none"/>
  <use href="#eye" transform="translate(153 215)"/>
  <use href="#eye" transform="translate(243 211) scale(-1 1)"/>
  <path fill="#b86752" d="M197 212L184 257Q200 269 212 253L198 256Z"/>
  <path fill="#ab3936" d="M167 282Q183 272 196 278Q208 270 230 278Q199 310 167 282"/>
  <path d="M173 282Q199 291 225 279" fill="none" stroke="#ffe7cf" stroke-width="3"/>
  <g fill="none" stroke="#35323a" stroke-width="3">
    <ellipse cx="151" cy="218" rx="44" ry="35"/><ellipse cx="244" cy="214" rx="44" ry="35"/>
    <path d="M194 210Q196 205 202 210M109 207L87 204M285 204L302 199"/>
  </g>
  <g fill="#ffce6d" stroke="#a9563e" stroke-width="2">
    <circle cx="89" cy="265" r="8"/><circle cx="295" cy="258" r="8"/>
    <path d="M89 275L77 301L89 314L101 301ZM295 268L282 294L295 307L308 294Z"/>
  </g>
</svg>`);

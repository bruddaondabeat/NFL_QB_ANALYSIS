# Third-party notices — dashboard

## ThreeUI Community

The skin prototypes in `dashboard/index.html` (Aurora, Terminal) adapt WebGL
backdrop techniques from, and embed fonts bundled by, **ThreeUI Community**
(https://github.com/MengTo/threeui), MIT License, Copyright (c) 2026 Meng To.
The Aurora backdrop is after `NebulaBackground`; the Terminal backdrop is after
`QuanteraTradingBackground`'s volumetric shafts. No Pro components or
threeui.com catalog media are used.

## Fonts (SIL Open Font License 1.1)

The following font software is embedded as data URIs in `dashboard/index.html`,
each licensed under the SIL Open Font License, Version 1.1
(https://openfontlicense.org):

- Lexend — Copyright 2018 The Lexend Project Authors
  (https://github.com/googlefonts/lexend), with Reserved Font Name "RevReading Lexend"
- Fragment Mono — Copyright 2022 The Fragment-Mono Project Authors
  (https://github.com/weiweihuanghuang/fragment-mono)
- Instrument Serif — Copyright 2022 The Instrument Serif Project Authors
  (https://github.com/Instrument/instrument-serif)
- Newsreader — Copyright 2020 The Newsreader Project Authors
  (https://github.com/productiontype/Newsreader)

## Data

All statistics sourced from the nflverse project via `nfl_data_py`.
This project is not affiliated with the National Football League.

## Team names, logos and colours

The team names, logos and related marks in `dashboard/assets/` are trademarks
of the National Football League and its member clubs. They are used here only
to identify the teams a quarterback played for, in a non-commercial portfolio
project. This project is not affiliated with, sponsored by or endorsed by the
NFL or any club. **No licence or permission from the NFL or its clubs has been
obtained, and none is claimed.** The marks are not covered by any licence that
applies to this project's own code.

**Source.** `dashboard/assets/logos/*.png` are the `squared_logos` tiles from
https://github.com/nflverse/nflverse-pbp (commit
`30ffeb074d043003c2b26fb7095a32550b2dc089`), the files that `team_logo_squared`
in `nflreadpy.load_teams()` points to. The source tiles are 200x200, already
cropped to a square on a team-colour background. They were resized here to
96x96 and saved as 128-colour PNGs; nothing was recoloured, redrawn or cropped
further. Names and colours in `dashboard/assets/teams.json` come from the same
team table; abbreviation aliases and notes were added by hand.

**What the source says about terms** (checked 2027-01-01):

- nflverse-pbp carries a Creative Commons Attribution 4.0 licence
  (https://github.com/nflverse/nflverse-pbp/blob/master/LICENSE.md). Its README
  and the logo folder say nothing specific about the logos. Section 2(b)(2) of
  that licence states "Patent and trademark rights are not licensed under this
  Public License", so it gives no trademark permission.
- nflreadpy is MIT licensed, which covers its code
  (https://github.com/nflverse/nflreadpy/blob/main/LICENSE.md).
- The nflreadr and nflplotR READMEs state: "NFL data accessed by this package
  belong to their respective owners, and are governed by their terms of use."
  (https://github.com/nflverse/nflreadr, https://github.com/nflverse/nflplotR)
- The NFL's own terms (https://www.nfl.com/legal/terms/) were not read in full;
  search excerpts show them asserting ownership of league and club logos. No
  permission for this kind of use was found.

**Outdated marks.** The source tiles date from September 2022. Those for CHI,
CLE, LA, NYJ and TEN no longer match the club's current primary logo and are
flagged `logo_outdated` in `teams.json`.

If a rights holder asks for the marks to be removed, delete
`dashboard/assets/logos/` and any copies embedded in the page; team
abbreviations on a team-colour chip serve as the replacement.

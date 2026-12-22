# Changelog

## [0.2.40](https://github.com/mgd43b/manicule/compare/v0.2.39...v0.2.40) (2026-12-22)


### Bug Fixes

* **deps:** bump huggingface-hub ([#622](https://github.com/mgd43b/manicule/issues/622)) ([fd77353](https://github.com/mgd43b/manicule/commit/fd7735387a8af441877b6108a37ea274088933ec))
* **deps:** bump the index-affecting-extraction group with 2 updates ([#623](https://github.com/mgd43b/manicule/issues/623)) ([e6df3e3](https://github.com/mgd43b/manicule/commit/e6df3e3f58728815486c42c1060907ee13baebad))
* **deps:** bump the runtime group with 3 updates ([#625](https://github.com/mgd43b/manicule/issues/625)) ([0eebf16](https://github.com/mgd43b/manicule/commit/0eebf1695d776432702763d80d7a6d8cdda88780))
* **deps:** bump transformers from 5.19.0 to 5.25.0 ([#626](https://github.com/mgd43b/manicule/issues/626)) ([e3a871e](https://github.com/mgd43b/manicule/commit/e3a871e571fd9607e3319d08640bb9bad77e746b))

## [0.2.39](https://github.com/mgd43b/manicule/compare/v0.2.38...v0.2.39) (2026-12-18)


### Bug Fixes

* **deps:** bump tree-sitter-language-pack from 2.1.1 to 2.2.0 in the index-affecting-extraction group across 1 directory ([#607](https://github.com/mgd43b/manicule/issues/607)) ([fad5794](https://github.com/mgd43b/manicule/commit/fad57948ee0509b64072fffab0dfb95b7c0e816d))


### Performance Improvements

* **storage:** check large FTS scopes before reading chunk payloads ([#620](https://github.com/mgd43b/manicule/issues/620)) ([37bb843](https://github.com/mgd43b/manicule/commit/37bb84301c887a5ba3bd74b710585ef75920f52e))

## [0.2.38](https://github.com/mgd43b/manicule/compare/v0.2.37...v0.2.38) (2026-12-18)


### Bug Fixes

* **deps:** bump astral-sh/uv ([#616](https://github.com/mgd43b/manicule/issues/616)) ([69214f3](https://github.com/mgd43b/manicule/commit/69214f3c2a54ed0ada3eefa4c2f022de49284f1a))
* **deps:** bump the runtime group with 4 updates ([#618](https://github.com/mgd43b/manicule/issues/618)) ([0c98bad](https://github.com/mgd43b/manicule/commit/0c98badb26e495601bc69d7ec5da3ac94a613c06))
* **parsers:** migrate offline grammars to tree-sitter-language-pack 2.1.1 ([#613](https://github.com/mgd43b/manicule/issues/613)) ([586bd8b](https://github.com/mgd43b/manicule/commit/586bd8b71baa561ab0a544e5104d59ca73e61343))

## [0.2.37](https://github.com/mgd43b/manicule/compare/v0.2.36...v0.2.37) (2026-12-18)


### Bug Fixes

* speed up scoped search, glossary expansion and SQLite writes ([#612](https://github.com/mgd43b/manicule/issues/612)) ([84c1b6b](https://github.com/mgd43b/manicule/commit/84c1b6bcd9fe37650bcb454f6df337fef461663f))

## [0.2.36](https://github.com/mgd43b/manicule/compare/v0.2.35...v0.2.36) (2026-12-18)


### Features

* prepare pinned git-site publications and preserve exact file routes ([#611](https://github.com/mgd43b/manicule/issues/611)) ([d73018c](https://github.com/mgd43b/manicule/commit/d73018c92a34cda0fe78c3b402d39b86dfc15e7c))


### Bug Fixes

* **deps:** bump astral-sh/uv ([#606](https://github.com/mgd43b/manicule/issues/606)) ([ce15014](https://github.com/mgd43b/manicule/commit/ce1501428103600a6bc14f3ce7962924a30dbb03))
* **deps:** bump huggingface-hub ([#605](https://github.com/mgd43b/manicule/issues/605)) ([3b583b3](https://github.com/mgd43b/manicule/commit/3b583b3f87061ba3cf7366f69e51dee616c6a4ac))
* **deps:** bump the runtime group with 5 updates ([#609](https://github.com/mgd43b/manicule/issues/609)) ([4d537ec](https://github.com/mgd43b/manicule/commit/4d537ecf1cb18a52f7adb6168d00b3ae66ab5c29))

## [0.2.35](https://github.com/mgd43b/manicule/compare/v0.2.34...v0.2.35) (2026-12-09)


### Bug Fixes

* keep authoring admission open during background maintenance ([#603](https://github.com/mgd43b/manicule/issues/603)) ([c00d069](https://github.com/mgd43b/manicule/commit/c00d069dc78e662877a8b5f20ab7acd1ddf427b4))

## [0.2.34](https://github.com/mgd43b/manicule/compare/v0.2.33...v0.2.34) (2026-12-08)


### Bug Fixes

* restore LanceDB ordering typecheck ([#601](https://github.com/mgd43b/manicule/issues/601)) ([488a6ef](https://github.com/mgd43b/manicule/commit/488a6ef5d30c8f9b792315c5886b365e701e01fd))

## [0.2.33](https://github.com/mgd43b/manicule/compare/v0.2.32...v0.2.33) (2026-12-08)


### Bug Fixes

* bound SQLite acquisition housekeeping writes ([#600](https://github.com/mgd43b/manicule/issues/600)) ([0128964](https://github.com/mgd43b/manicule/commit/01289640cbf342d1d1a4187f4c6731ab43e3ddc4))
* **deps:** bump astral-sh/uv ([#596](https://github.com/mgd43b/manicule/issues/596)) ([f39d756](https://github.com/mgd43b/manicule/commit/f39d7560bc1ed1aac561c2d96185a65992bbdf6a))
* **deps:** bump filelock from 4.2.1 to 4.3.0 ([#595](https://github.com/mgd43b/manicule/issues/595)) ([18e7720](https://github.com/mgd43b/manicule/commit/18e7720f350bede4af2896bf6206904bb5a7c6b3))
* **deps:** bump the index-affecting-extraction group across 1 directory with 3 updates ([#590](https://github.com/mgd43b/manicule/issues/590)) ([3ec7820](https://github.com/mgd43b/manicule/commit/3ec7820a81c0d8a81752f10cf269d5aeec305028))
* **deps:** bump the runtime group with 5 updates ([#591](https://github.com/mgd43b/manicule/issues/591)) ([eade644](https://github.com/mgd43b/manicule/commit/eade6446b15bf2ce39c52cd19e5a90b56bda390f))
* **deps:** bump the runtime group with 8 updates ([#599](https://github.com/mgd43b/manicule/issues/599)) ([9d11003](https://github.com/mgd43b/manicule/commit/9d110038053079fe39b5bf7efc438d2ac12a8348))
* **deps:** bump tree-sitter-language-pack ([#597](https://github.com/mgd43b/manicule/issues/597)) ([74477fd](https://github.com/mgd43b/manicule/commit/74477fdeed82a5b5e70b24f28332bd693fbe8e73))
* stop widening a dense search once its ranking falls under the floor ([#594](https://github.com/mgd43b/manicule/issues/594)) ([73a71f2](https://github.com/mgd43b/manicule/commit/73a71f22b1f2f5f8c0f14050d7888e83c4babf59))

## [0.2.32](https://github.com/mgd43b/manicule/compare/v0.2.31...v0.2.32) (2026-11-30)


### Bug Fixes

* **deps:** bump astral-sh/uv ([#584](https://github.com/mgd43b/manicule/issues/584)) ([3a2da3b](https://github.com/mgd43b/manicule/commit/3a2da3b16fd5aa8b0105ec1557d3298010a7df2e))
* **deps:** bump huggingface-hub ([#583](https://github.com/mgd43b/manicule/issues/583)) ([dd480f5](https://github.com/mgd43b/manicule/commit/dd480f597c726bb991ec8d670c3685a9e4bad240))
* serve before migrating legacy snapshots, and make the migration cheap ([#581](https://github.com/mgd43b/manicule/issues/581)) ([7663bc5](https://github.com/mgd43b/manicule/commit/7663bc52e32e58d5473ced9e245bfd4bd446562f))

## [0.2.31](https://github.com/mgd43b/manicule/compare/v0.2.30...v0.2.31) (2026-11-24)


### Bug Fixes

* **deps:** bump astral-sh/uv ([#575](https://github.com/mgd43b/manicule/issues/575)) ([1c6d85a](https://github.com/mgd43b/manicule/commit/1c6d85ac895f2165ff92d673cad9dfd2e92c70f0))
* **deps:** bump the index-affecting-embedding group with 2 updates ([#573](https://github.com/mgd43b/manicule/issues/573)) ([33869a5](https://github.com/mgd43b/manicule/commit/33869a52228cad65f0091a3c3c9ffb90a878b7d4))
* **deps:** bump the runtime group with 8 updates ([#578](https://github.com/mgd43b/manicule/issues/578)) ([4cbf3a8](https://github.com/mgd43b/manicule/commit/4cbf3a8b6dc9ea322727384a96e119eef20a6358))
* **deps:** bump tree-sitter-language-pack ([#576](https://github.com/mgd43b/manicule/issues/576)) ([8559f7f](https://github.com/mgd43b/manicule/commit/8559f7fc927dc634f752f16e76939218a8abf92f))
* **deps:** bump tree-sitter-language-pack ([#576](https://github.com/mgd43b/manicule/issues/576)) ([061fc41](https://github.com/mgd43b/manicule/commit/061fc418b8b8bf30b6b64aff2e54fb32ad415433))
* **retrieval:** promote exact titles supported by the dense leader ([#571](https://github.com/mgd43b/manicule/issues/571)) ([319119b](https://github.com/mgd43b/manicule/commit/319119b02e66836026aa370048f27faf5b2f1c02))

## [0.2.30](https://github.com/mgd43b/manicule/compare/v0.2.29...v0.2.30) (2026-11-21)


### Performance Improvements

* keep authoring responsive during sync, make Qdrant checksum counts and FTS ranking cheap ([#569](https://github.com/mgd43b/manicule/issues/569)) ([8084945](https://github.com/mgd43b/manicule/commit/8084945c0914af10c26689410cfa9426eb83f472))

## [0.2.29](https://github.com/mgd43b/manicule/compare/v0.2.28...v0.2.29) (2026-11-19)


### Bug Fixes

* **deps:** bump dnspython from 2.9.0 to 2.9.2 ([#562](https://github.com/mgd43b/manicule/issues/562)) ([24e8cbb](https://github.com/mgd43b/manicule/commit/24e8cbb9782f3659108b3402afad61bc2b07b6fb))
* **deps:** bump opentelemetry-api from 1.45.1 to 1.45.2 ([#563](https://github.com/mgd43b/manicule/issues/563)) ([c8cd0ff](https://github.com/mgd43b/manicule/commit/c8cd0ff601d64ffd51f0fe131698f945b92a1373))
* **deps:** bump the index-affecting-extraction group with 3 updates ([#565](https://github.com/mgd43b/manicule/issues/565)) ([1aec3b1](https://github.com/mgd43b/manicule/commit/1aec3b1c12b955da794bf974bdeb4cde66f39f89))
* **deps:** bump the runtime group with 7 updates ([#567](https://github.com/mgd43b/manicule/issues/567)) ([945b1a2](https://github.com/mgd43b/manicule/commit/945b1a2c30c0cd010fa0aa58276f3669dc3cb497))

## [0.2.28](https://github.com/mgd43b/manicule/compare/v0.2.27...v0.2.28) (2026-11-13)


### Features

* **authoring:** a new collection is its first write; remove and move authored documents ([#560](https://github.com/mgd43b/manicule/issues/560)) ([334b17c](https://github.com/mgd43b/manicule/commit/334b17c0741473362b8d64fdaaffcffb526ea981))

## [0.2.27](https://github.com/mgd43b/manicule/compare/v0.2.26...v0.2.27) (2026-11-12)


### Performance Improvements

* faster search, ingest and CLI startup without changing what is indexed ([#558](https://github.com/mgd43b/manicule/issues/558)) ([f61d55c](https://github.com/mgd43b/manicule/commit/f61d55c12ee53bf0cb2763259646890463f85c86))

## [0.2.26](https://github.com/mgd43b/manicule/compare/v0.2.25...v0.2.26) (2026-11-11)


### Features

* **connectors:** index the documents in a Git repository, local or remote ([#555](https://github.com/mgd43b/manicule/issues/555)) ([d3dc18a](https://github.com/mgd43b/manicule/commit/d3dc18a3365326f2f96e11180d689f07cee9e837))

## [0.2.25](https://github.com/mgd43b/manicule/compare/v0.2.24...v0.2.25) (2026-11-11)


### Features

* **connectors:** add an Outlook connector for Microsoft 365 mail and calendar ([#546](https://github.com/mgd43b/manicule/issues/546)) ([c6fbd46](https://github.com/mgd43b/manicule/commit/c6fbd46bf2021049398f005d5198a705471e6f96))
* **connectors:** index a Trilium Notes server ([#547](https://github.com/mgd43b/manicule/issues/547)) ([78d8ba7](https://github.com/mgd43b/manicule/commit/78d8ba7ffa3f8de83ffb86f88e61abaad8ab4ecc))
* restrict sources to reader groups, enforced at the hydrating join and on the way out ([#548](https://github.com/mgd43b/manicule/issues/548)) ([ce5b89a](https://github.com/mgd43b/manicule/commit/ce5b89a5659ad30c25d5f2080c2db4f794f9e8f2))
* reuse stored vectors across workspaces with the same embedding input ([#550](https://github.com/mgd43b/manicule/issues/550)) ([4289e62](https://github.com/mgd43b/manicule/commit/4289e6264144a37638f9dbf5b06f33484a7d6309))


### Bug Fixes

* **deps:** bump the index-affecting-extraction group across 1 directory with 3 updates ([#551](https://github.com/mgd43b/manicule/issues/551)) ([6c0dd52](https://github.com/mgd43b/manicule/commit/6c0dd52286d40464e61ffedd86cbebc1748dfeb1))
* **deps:** bump the runtime group across 1 directory with 8 updates ([#552](https://github.com/mgd43b/manicule/issues/552)) ([043884a](https://github.com/mgd43b/manicule/commit/043884a323225dd00bc41efab58fdedb473344d0))
* **deps:** hold typer below 0.29, which the CLI cannot build on ([#549](https://github.com/mgd43b/manicule/issues/549)) ([4c113a2](https://github.com/mgd43b/manicule/commit/4c113a25410768b9facb6d4fb2da21f2b16a5cd6))

## [0.2.24](https://github.com/mgd43b/manicule/compare/v0.2.23...v0.2.24) (2026-11-02)


### Bug Fixes

* **deps:** bump astral-sh/uv ([#537](https://github.com/mgd43b/manicule/issues/537)) ([3d5387a](https://github.com/mgd43b/manicule/commit/3d5387abde6e4bccae706583192d147e4b4ec297))
* **deps:** bump the index-affecting-embedding group with 2 updates ([#535](https://github.com/mgd43b/manicule/issues/535)) ([a4695a9](https://github.com/mgd43b/manicule/commit/a4695a91abdd6f4d85d6d98c180a13e2c131e2d6))
* **deps:** bump the runtime group with 6 updates ([#539](https://github.com/mgd43b/manicule/issues/539)) ([50c4591](https://github.com/mgd43b/manicule/commit/50c4591036f1ac030a2ebe0f9e382d165f9480d0))

## [0.2.23](https://github.com/mgd43b/manicule/compare/v0.2.22...v0.2.23) (2026-10-31)


### Features

* **auth:** sign in with a handle and password, and manage your own keys and password ([#531](https://github.com/mgd43b/manicule/issues/531)) ([517ec99](https://github.com/mgd43b/manicule/commit/517ec990ff4a8715a04af64b952e3bcf6b1dd28f))


### Bug Fixes

* **deps:** bump joserfc from 1.7.4 to 1.7.6 ([#532](https://github.com/mgd43b/manicule/issues/532)) ([1c4ab11](https://github.com/mgd43b/manicule/commit/1c4ab111c6897f8a3113723b5e1e86d5e22d29d0))

## [0.2.22](https://github.com/mgd43b/manicule/compare/v0.2.21...v0.2.22) (2026-10-30)


### Features

* **auth:** local users and browser sign-in with an API key ([#528](https://github.com/mgd43b/manicule/issues/528)) ([4340fb8](https://github.com/mgd43b/manicule/commit/4340fb866c8a95033fc2e65e7ed26b4d96a56d0e))

## [0.2.21](https://github.com/mgd43b/manicule/compare/v0.2.20...v0.2.21) (2026-10-29)


### Bug Fixes

* **api:** keep /readyz and doctor answering when the process is busy ([#520](https://github.com/mgd43b/manicule/issues/520)) ([e985548](https://github.com/mgd43b/manicule/commit/e9855487ea7ea4e6469d37c47554882dbc47b254))
* **connectors:** decide robots rules by longest match on every Python 3.14 ([#526](https://github.com/mgd43b/manicule/issues/526)) ([e4b5707](https://github.com/mgd43b/manicule/commit/e4b570752b13d09c0181837549e1f21826c74690))
* **web:** dashboard from a shared snapshot; reindex --stale --dry-run as a count ([#519](https://github.com/mgd43b/manicule/issues/519)) ([09dbc1e](https://github.com/mgd43b/manicule/commit/09dbc1e57da50220e3c9a08878ee74efd011fafa))


### Performance Improvements

* **ingest:** page the stale re-parse sweep by keyset, not offset ([#523](https://github.com/mgd43b/manicule/issues/523)) ([b617691](https://github.com/mgd43b/manicule/commit/b617691ebd0b6fe94fbd65e3ce211cc63bd36baf))

## [0.2.20](https://github.com/mgd43b/manicule/compare/v0.2.19...v0.2.20) (2026-10-28)


### Features

* **ingest:** time the writer queue, members, store reads and the event loop ([#517](https://github.com/mgd43b/manicule/issues/517)) ([3b63d76](https://github.com/mgd43b/manicule/commit/3b63d761eba5419508ec9cec9fba1d2f17c022a0))

## [0.2.19](https://github.com/mgd43b/manicule/compare/v0.2.18...v0.2.19) (2026-10-27)


### Bug Fixes

* **ingest:** write the ingest progress lines somewhere when a server starts ([#515](https://github.com/mgd43b/manicule/issues/515)) ([c2dc6fe](https://github.com/mgd43b/manicule/commit/c2dc6fe69c42057a4823f2df00857e72d6d85058))

## [0.2.18](https://github.com/mgd43b/manicule/compare/v0.2.17...v0.2.18) (2026-10-27)


### Bug Fixes

* **ingest:** queue document writes and retry a lost writer slot, and type a held acquisition lease ([#512](https://github.com/mgd43b/manicule/issues/512)) ([300fece](https://github.com/mgd43b/manicule/commit/300fece849110db9b540b6fb322e47fd5dedcd22))

## [0.2.17](https://github.com/mgd43b/manicule/compare/v0.2.16...v0.2.17) (2026-10-27)


### Features

* **ingest:** report where a run's time went, per stage, while it runs ([#510](https://github.com/mgd43b/manicule/issues/510)) ([289ebf1](https://github.com/mgd43b/manicule/commit/289ebf178fc70acc6e72c295118330c3f6c3093d))
* **parsers:** index calendar invitations and .ics files ([#506](https://github.com/mgd43b/manicule/issues/506)) ([9ac72b1](https://github.com/mgd43b/manicule/commit/9ac72b16301a4fa83f1d20c9185e62bc4c3a94fc))
* **parsers:** open gzip and tar members as documents of their own ([#507](https://github.com/mgd43b/manicule/issues/507)) ([db4b041](https://github.com/mgd43b/manicule/commit/db4b0411780565ae5bb4715e2ebde9ff22351dd1))


### Bug Fixes

* **deps:** bump dnspython from 2.8.0 to 2.9.0 ([#509](https://github.com/mgd43b/manicule/issues/509)) ([1983c71](https://github.com/mgd43b/manicule/commit/1983c714b428b9229df9e0ba3d28a409a3fbd4f7))
* **deps:** bump the runtime group with 11 updates ([#498](https://github.com/mgd43b/manicule/issues/498)) ([3e94098](https://github.com/mgd43b/manicule/commit/3e94098071eddc1e19ced03f8e945392190cedb3))

## [0.2.16](https://github.com/mgd43b/manicule/compare/v0.2.15...v0.2.16) (2026-10-27)


### Bug Fixes

* **deps:** bump selectolax ([#496](https://github.com/mgd43b/manicule/issues/496)) ([8cca5ee](https://github.com/mgd43b/manicule/commit/8cca5ee37bb56cfdecbc879a5d85dea0db2f0585))


### Performance Improvements

* **ingest:** stop renewing the lease three times before each document is published ([#502](https://github.com/mgd43b/manicule/issues/502)) ([2fe22c7](https://github.com/mgd43b/manicule/commit/2fe22c7ea687ec6590f363abfa435c7bcccf058c))

## [0.2.15](https://github.com/mgd43b/manicule/compare/v0.2.14...v0.2.15) (2026-10-25)


### Bug Fixes

* **storage:** admit a retained blob in constant time, not by scanning every blob retained before it ([#493](https://github.com/mgd43b/manicule/issues/493)) ([944d4b0](https://github.com/mgd43b/manicule/commit/944d4b0590679f49cccfa6c6f80e51cec979c3ad))

## [0.2.14](https://github.com/mgd43b/manicule/compare/v0.2.13...v0.2.14) (2026-10-24)


### Bug Fixes

* **deps:** bump fastmcp from 4.1.1 to 4.1.2 ([#477](https://github.com/mgd43b/manicule/issues/477)) ([2ae8cdf](https://github.com/mgd43b/manicule/commit/2ae8cdfc7f496181e5f3b71b39a8fbf715b0274d))
* **deps:** bump fastmcp-slim from 4.1.1 to 4.1.2 ([#478](https://github.com/mgd43b/manicule/issues/478)) ([a60e794](https://github.com/mgd43b/manicule/commit/a60e794e1c63f16b5a166fa002df33022f4e3196))
* **deps:** bump filelock from 3.32.2 to 4.2.1 ([#479](https://github.com/mgd43b/manicule/issues/479)) ([018bd3a](https://github.com/mgd43b/manicule/commit/018bd3a603ac383b05787bcc1250d724af241148))
* **deps:** bump setuptools from 84.0.0 to 84.1.0 ([#480](https://github.com/mgd43b/manicule/issues/480)) ([8a11b83](https://github.com/mgd43b/manicule/commit/8a11b83a2b9ee501429bc3ed3436f419a652a696))
* **retrieval:** drop function words from the lexical match so questions reach BM25 ([#482](https://github.com/mgd43b/manicule/issues/482)) ([37654a7](https://github.com/mgd43b/manicule/commit/37654a7e48961f911447c75450af1f7f2819ee7a))
* **retrieval:** match any content word in the lexical leg, chosen by a pre-registered third round ([#485](https://github.com/mgd43b/manicule/issues/485)) ([49fff98](https://github.com/mgd43b/manicule/commit/49fff98390cdf7e825592673091e8899f781c6ca))

## [0.2.13](https://github.com/mgd43b/manicule/compare/v0.2.12...v0.2.13) (2026-10-23)


### Features

* add the Gmail configuration model and OAuth refresh-token credential ([#468](https://github.com/mgd43b/manicule/issues/468)) ([08030b1](https://github.com/mgd43b/manicule/commit/08030b1a3ba7a6a3d73aa04b4349c4088630ed53))
* **connectors:** add the Gmail connector with history-based discovery, raw fetch and complete reconciliation ([#473](https://github.com/mgd43b/manicule/issues/473)) ([6e9e7b2](https://github.com/mgd43b/manicule/commit/6e9e7b2e4eed33f0c3cd7989bce90a5ff4ad46a8))
* **connectors:** add the Gmail REST client and a synthetic Gmail ([#467](https://github.com/mgd43b/manicule/issues/467)) ([6918f4b](https://github.com/mgd43b/manicule/commit/6918f4b1d2372efdf08223c5e2020c4283abb272))
* **connectors:** mint a Gmail refresh token with connector login ([#472](https://github.com/mgd43b/manicule/issues/472)) ([1476d80](https://github.com/mgd43b/manicule/commit/1476d80110fe1c21ace5ef8265985ed615ea0581))
* refuse to serve a sensitive source with authentication off ([#471](https://github.com/mgd43b/manicule/issues/471)) ([4268a60](https://github.com/mgd43b/manicule/commit/4268a6089ccbba2ffbd0fc50ccdc7706f6acbd51))
* **retrieval:** collapse what a mail thread repeats, measured on synthetic threads ([#474](https://github.com/mgd43b/manicule/issues/474)) ([f62c8ee](https://github.com/mgd43b/manicule/commit/f62c8eee95a7cd683bc3e7a649ec8f9830eb5828))
* run reconciliation so documents that left their source stop being searchable ([#470](https://github.com/mgd43b/manicule/issues/470)) ([044c2d4](https://github.com/mgd43b/manicule/commit/044c2d4c8f596e724c7520282487453637ceff94))


### Bug Fixes

* **connectors:** split a Gmail listing page larger than one durable batch ([#475](https://github.com/mgd43b/manicule/issues/475)) ([50d41c5](https://github.com/mgd43b/manicule/commit/50d41c570754323d6c3a3f9cc7aa9ea3df684cde))
* **deps:** bump certifi from 2026.7.22 to 2026.10.19 ([#455](https://github.com/mgd43b/manicule/issues/455)) ([9bce2ce](https://github.com/mgd43b/manicule/commit/9bce2ced4d877596218ca3192598a3423dd9f4a8))
* **deps:** bump opentelemetry-api from 1.44.0 to 1.45.1 ([#454](https://github.com/mgd43b/manicule/issues/454)) ([74a0658](https://github.com/mgd43b/manicule/commit/74a065814f32c17e8279551a3f9499f42756948e))

## [0.2.12](https://github.com/mgd43b/manicule/compare/v0.2.11...v0.2.12) (2026-10-22)


### Miscellaneous Chores

* request release 0.2.12 ([#449](https://github.com/mgd43b/manicule/issues/449)) ([8dd3d32](https://github.com/mgd43b/manicule/commit/8dd3d32d188443c4dd205751422452953a7c3a1a))

## [0.2.11](https://github.com/mgd43b/manicule/compare/v0.2.10...v0.2.11) (2026-10-15)


### Features

* structured memories that cite where they were said ([#428](https://github.com/mgd43b/manicule/issues/428)) ([2aa19b5](https://github.com/mgd43b/manicule/commit/2aa19b5ccec68b363640300a68152d68bca87039))


### Bug Fixes

* open an ONNX model whose weights a hub cache keeps in another directory ([#433](https://github.com/mgd43b/manicule/issues/433)) ([291cd71](https://github.com/mgd43b/manicule/commit/291cd71baaa848199f6e284053181ad808d3717d))

## [0.2.10](https://github.com/mgd43b/manicule/compare/v0.2.9...v0.2.10) (2026-09-25)


### Bug Fixes

* **deps:** take the runtime-group bump, following authlib 1.8 onto httpx2 ([#409](https://github.com/mgd43b/manicule/issues/409)) ([7e2c2e3](https://github.com/mgd43b/manicule/commit/7e2c2e38682389f1cb7d8a0971ec5727473e0f6b))
* **ingest:** stop parser library versions refusing every write into an existing index ([#411](https://github.com/mgd43b/manicule/issues/411)) ([12ac923](https://github.com/mgd43b/manicule/commit/12ac9237fc870e7c76a754ea0d6547920cfd5a83))

## [0.2.9](https://github.com/mgd43b/manicule/compare/v0.2.8...v0.2.9) (2026-09-24)


### Features

* **security:** team mode — people and sign-in, rate limits, alerts, cross-workspace search ([#405](https://github.com/mgd43b/manicule/issues/405)) ([7152ce3](https://github.com/mgd43b/manicule/commit/7152ce375fe201c1bd8d74a71482723c7d03fe41))

## [0.2.8](https://github.com/mgd43b/manicule/compare/v0.2.7...v0.2.8) (2026-09-19)


### Features

* **ingest:** re-embed every indexed document under an unchanged fingerprint ([#398](https://github.com/mgd43b/manicule/issues/398)) ([05783ed](https://github.com/mgd43b/manicule/commit/05783ed186e824ffdb2e57cbfef9e448bc294b89))

## [0.2.7](https://github.com/mgd43b/manicule/compare/v0.2.6...v0.2.7) (2026-09-16)


### Features

* **storage:** configure the Qdrant collection's shape, and apply it to collections that exist ([#396](https://github.com/mgd43b/manicule/issues/396)) ([b0ca437](https://github.com/mgd43b/manicule/commit/b0ca4375e37a3142fc9e50fb2a046a639e5636cc))

## [0.2.6](https://github.com/mgd43b/manicule/compare/v0.2.5...v0.2.6) (2026-09-16)


### Features

* persist HTTP and MCP request logs ([#389](https://github.com/mgd43b/manicule/issues/389)) ([66e8371](https://github.com/mgd43b/manicule/commit/66e8371b8c4f7de33740ee06f1d91f1df2abdad0))

## [0.2.5](https://github.com/mgd43b/manicule/compare/v0.2.4...v0.2.5) (2026-09-16)


### Features

* **storage:** carry an existing vector index to another backend without re-embedding ([#387](https://github.com/mgd43b/manicule/issues/387)) ([3dbef8c](https://github.com/mgd43b/manicule/commit/3dbef8cb3caccc2aa73838503afd821fc5510595))

## [0.2.4](https://github.com/mgd43b/manicule/compare/v0.2.3...v0.2.4) (2026-09-15)


### Features

* **collections:** report a corpus no collection holds ([#382](https://github.com/mgd43b/manicule/issues/382)) ([572f3eb](https://github.com/mgd43b/manicule/commit/572f3eb32b54145e77e668ea4a972d8a45fc50f4))
* **connectors:** give the filesystem connector an exclude, as git-site has ([#383](https://github.com/mgd43b/manicule/issues/383)) ([3bd76db](https://github.com/mgd43b/manicule/commit/3bd76dbd80abfb353402688cae19f3e485e37290))


### Bug Fixes

* **rebuild:** stop an incremental snapshot retiring documents it never named ([#384](https://github.com/mgd43b/manicule/issues/384)) ([7489400](https://github.com/mgd43b/manicule/commit/74894000d1cf9dc322b5f089ce7253ee99e88f4d))
* **storage:** reset a derived index on every configured vector backend ([#381](https://github.com/mgd43b/manicule/issues/381)) ([93745d8](https://github.com/mgd43b/manicule/commit/93745d88557357675c7ec5e29f8c83c0c3b539aa))

## [0.2.3](https://github.com/mgd43b/manicule/compare/v0.2.2...v0.2.3) (2026-09-15)


### Bug Fixes

* **bind:** stop the bind policy refusing commands that never bind ([#375](https://github.com/mgd43b/manicule/issues/375)) ([3032412](https://github.com/mgd43b/manicule/commit/3032412c0f50ee1ca63c98fa6fbe869f01e5f453))

## [0.2.2](https://github.com/mgd43b/manicule/compare/v0.2.1...v0.2.2) (2026-09-15)


### Bug Fixes

* **packaging:** pin manicule in every sibling package, and catch a missing pin ([#373](https://github.com/mgd43b/manicule/issues/373)) ([21b112f](https://github.com/mgd43b/manicule/commit/21b112fbb5115df27623f78d970a971d8fefb128))

## [0.2.1](https://github.com/mgd43b/manicule/compare/v0.2.0...v0.2.1) (2026-09-15)


### Bug Fixes

* **plugins:** admit manicule 0.2, which every plugin refused ([#370](https://github.com/mgd43b/manicule/issues/370)) ([14a82d5](https://github.com/mgd43b/manicule/commit/14a82d5ac6b48dc2ee512d0bd51ac0b7f720cc1a))

## [0.2.0](https://github.com/mgd43b/manicule/compare/v0.1.23...v0.2.0) (2026-09-15)


### ⚠ BREAKING CHANGES

* **serve:** --no-authentication serves authoring, which is what it is for ([#366](https://github.com/mgd43b/manicule/issues/366))

### Features

* **collections:** a rule can name a directory, so a synced file joins it ([#365](https://github.com/mgd43b/manicule/issues/365)) ([8b10bfe](https://github.com/mgd43b/manicule/commit/8b10bfeddc615a53747cb60910f18a346fc9346e))
* **serve:** --no-authentication serves authoring, which is what it is for ([#366](https://github.com/mgd43b/manicule/issues/366)) ([ddfcb85](https://github.com/mgd43b/manicule/commit/ddfcb85f958b9c94eb4ecc1c47c973cc1405ba80))


### Bug Fixes

* **release:** stop re-pulling 1.7 GB per release — the Xet log, and the venv's timestamped bytecode ([#364](https://github.com/mgd43b/manicule/issues/364)) ([a117b6b](https://github.com/mgd43b/manicule/commit/a117b6b8329e94ee4a66c8c81693ac550180ceba))
* **tests:** make a leaked connection name itself, and stop a busy writer costing a lease ([#368](https://github.com/mgd43b/manicule/issues/368)) ([a563f0d](https://github.com/mgd43b/manicule/commit/a563f0d3acadc003e63f610c0717abe779d588d5))

## [0.1.23](https://github.com/mgd43b/manicule/compare/v0.1.22...v0.1.23) (2026-09-14)


### Bug Fixes

* **serve:** let --no-authentication reach the preflight that refuses first ([#361](https://github.com/mgd43b/manicule/issues/361)) ([5caf16b](https://github.com/mgd43b/manicule/commit/5caf16b50a53a4129313a3906f01f885d0425330))

## [0.1.22](https://github.com/mgd43b/manicule/compare/v0.1.21...v0.1.22) (2026-09-14)


### Bug Fixes

* keep backend-agnostic paths free of LanceDB so Qdrant runs without AVX2 ([#358](https://github.com/mgd43b/manicule/issues/358)) ([36c2dc9](https://github.com/mgd43b/manicule/commit/36c2dc985fc32f5917448ae64b948ba85138b8b3))
* **release:** make the image's layers reproducible so releases share the model layer ([#356](https://github.com/mgd43b/manicule/issues/356)) ([2912b88](https://github.com/mgd43b/manicule/commit/2912b88084918591010fe766d70f9fde6468dc7f))
* **runtime:** require the configured backend, not just the protocol, before Lance-specific work ([#359](https://github.com/mgd43b/manicule/issues/359)) ([bbb0df8](https://github.com/mgd43b/manicule/commit/bbb0df85d07299036520e79faccfc8f93c16b2d0))

## [0.1.21](https://github.com/mgd43b/manicule/compare/v0.1.20...v0.1.21) (2026-09-14)


### Features

* **embedding:** core-owned query/document prefixes, and an ollama backend usable in the container ([#354](https://github.com/mgd43b/manicule/issues/354)) ([eed3337](https://github.com/mgd43b/manicule/commit/eed33378c8e4c19d75ce1c6f2dcbbbd07c40e6cc))

## [0.1.20](https://github.com/mgd43b/manicule/compare/v0.1.19...v0.1.20) (2026-09-14)


### Bug Fixes

* **packaging:** ship manicule-ollama in the image and publish it to PyPI ([#352](https://github.com/mgd43b/manicule/issues/352)) ([6030415](https://github.com/mgd43b/manicule/commit/60304151e1468a8debf47f1996c753563338e201))

## [0.1.19](https://github.com/mgd43b/manicule/compare/v0.1.18...v0.1.19) (2026-09-14)


### Performance Improvements

* **ci:** run each test shard in parallel, and read the pins rather than the prose ([#347](https://github.com/mgd43b/manicule/issues/347)) ([c420935](https://github.com/mgd43b/manicule/commit/c420935f7aef8fa1600d81db2295c7a2328524f9))
* **tests:** migrate the database once and copy it, rather than per test ([#351](https://github.com/mgd43b/manicule/issues/351)) ([3724d91](https://github.com/mgd43b/manicule/commit/3724d912b84490122679f5f9da4f3371726cc409))

## [0.1.18](https://github.com/mgd43b/manicule/compare/v0.1.17...v0.1.18) (2026-09-13)


### Features

* **storage:** serve the vector index from a Qdrant server ([#346](https://github.com/mgd43b/manicule/issues/346)) ([393f615](https://github.com/mgd43b/manicule/commit/393f615398183aaa1f9ae711b2501dacf72be4ce))

## [0.1.17](https://github.com/mgd43b/manicule/compare/v0.1.16...v0.1.17) (2026-09-13)


### Features

* **container:** publish the image to ghcr.io on release ([#338](https://github.com/mgd43b/manicule/issues/338)) ([88360d2](https://github.com/mgd43b/manicule/commit/88360d2f0d9ffe66fc6b276536a4b8e09ee0786d))

## [0.1.16](https://github.com/mgd43b/manicule/compare/v0.1.15...v0.1.16) (2026-09-13)


### Features

* author documents into the corpus, and extract [[wikilinks]] as relations ([#336](https://github.com/mgd43b/manicule/issues/336)) ([67f1da5](https://github.com/mgd43b/manicule/commit/67f1da51239930944939de78d6bce0e6afb49622))

## [0.1.15](https://github.com/mgd43b/manicule/compare/v0.1.14...v0.1.15) (2026-09-01)


### Features

* answer a question from several searches with `research` ([#326](https://github.com/mgd43b/manicule/issues/326)) ([fc0d702](https://github.com/mgd43b/manicule/commit/fc0d702f79d8dd0c4fd58659afec13b99e633a2d))


### Bug Fixes

* follow the grammar pack when a configured cache stopped being the library directory ([#328](https://github.com/mgd43b/manicule/issues/328)) ([e594a99](https://github.com/mgd43b/manicule/commit/e594a99f60fa783e049e7d39454ca3fbb37aa256))
* stop a policy drop silently changing the context's tokenizer ([#325](https://github.com/mgd43b/manicule/issues/325)) ([21e9114](https://github.com/mgd43b/manicule/commit/21e9114c76bc0349509ffde157cb64d0f87526ea))
* stop a takeover test racing the machine it runs on ([#329](https://github.com/mgd43b/manicule/issues/329)) ([4a312fb](https://github.com/mgd43b/manicule/commit/4a312fb6e2cbf189af1eb23ff53acfa4b73b320c))
* use a renewed browser session without a restart, and install the host for the right workspace ([#330](https://github.com/mgd43b/manicule/issues/330)) ([0f36215](https://github.com/mgd43b/manicule/commit/0f36215a175049d1e183f018a2e835452ba3d45b))

## [0.1.14](https://github.com/mgd43b/manicule/compare/v0.1.13...v0.1.14) (2026-08-27)


### Features

* **api:** resolve a cached document by page id, URI or document id ([#318](https://github.com/mgd43b/manicule/issues/318)) ([46b2338](https://github.com/mgd43b/manicule/commit/46b233830ff83de0e74678a9b17d850f5828f056))

## [0.1.13](https://github.com/mgd43b/manicule/compare/v0.1.12...v0.1.13) (2026-08-26)


### Bug Fixes

* 25 correctness defects and 8 performance hotspots found by a full-project review ([#316](https://github.com/mgd43b/manicule/issues/316)) ([8dd6fae](https://github.com/mgd43b/manicule/commit/8dd6faedbaa84d05c7acc9d87967901898962ef2))

## [0.1.12](https://github.com/mgd43b/manicule/compare/v0.1.11...v0.1.12) (2026-08-25)


### Bug Fixes

* harden publication leases and watermark clearing ([#314](https://github.com/mgd43b/manicule/issues/314)) ([a4acdc8](https://github.com/mgd43b/manicule/commit/a4acdc8272d4cfc5871f2f476cfc70b918a0220d))

## [0.1.11](https://github.com/mgd43b/manicule/compare/v0.1.10...v0.1.11) (2026-08-25)


### Features

* **connectors:** add Git-backed site indexing ([#311](https://github.com/mgd43b/manicule/issues/311)) ([44e9438](https://github.com/mgd43b/manicule/commit/44e943877577de23eae00f05e685114c24af7aaf))


### Bug Fixes

* recover snapshot and publication retries ([#313](https://github.com/mgd43b/manicule/issues/313)) ([d3647bf](https://github.com/mgd43b/manicule/commit/d3647bfaec77aee754bcc5e9ecaefc9694925c73))

## [0.1.10](https://github.com/mgd43b/manicule/compare/v0.1.9...v0.1.10) (2026-08-24)


### Performance Improvements

* make rebuild replay fast and restartable ([#309](https://github.com/mgd43b/manicule/issues/309)) ([2f90e5a](https://github.com/mgd43b/manicule/commit/2f90e5ac8dba0f775232bf2554646e5fc5624307))

## [0.1.9](https://github.com/mgd43b/manicule/compare/v0.1.8...v0.1.9) (2026-08-24)


### Performance Improvements

* accelerate rebuild and re-embed replay ([#287](https://github.com/mgd43b/manicule/issues/287)) ([f0de4b0](https://github.com/mgd43b/manicule/commit/f0de4b0bb2751101905e68aebe72ca5fb7fed85c))
* batch re-embedding by chunk budget ([#286](https://github.com/mgd43b/manicule/issues/286)) ([21ef18d](https://github.com/mgd43b/manicule/commit/21ef18d2ccdc40f18e7ba58446e2796b470f7808))
* batch rebuild validation ([#288](https://github.com/mgd43b/manicule/issues/288)) ([e30053d](https://github.com/mgd43b/manicule/commit/e30053d4107493bf57df9899d4569e7c8d1e1abc))
* reuse validation checkpoints after takeover replay ([#289](https://github.com/mgd43b/manicule/issues/289)) ([ac8e821](https://github.com/mgd43b/manicule/commit/ac8e821f099d3bbbbfdf1f0406295386bdaf5dd7))

## [0.1.8](https://github.com/mgd43b/manicule/compare/v0.1.7...v0.1.8) (2026-08-22)


### Bug Fixes

* **connectors:** harden Confluence sync consistency ([#281](https://github.com/mgd43b/manicule/issues/281)) ([01be99f](https://github.com/mgd43b/manicule/commit/01be99fef87db986336d9f3acbdcba1ce6d5fe9e))


### Performance Improvements

* avoid re-planning immutable re-embed snapshots ([#282](https://github.com/mgd43b/manicule/issues/282)) ([e453978](https://github.com/mgd43b/manicule/commit/e45397823736a044194b98aed403e3672e74dcf7))
* reuse verified re-embed snapshots ([#278](https://github.com/mgd43b/manicule/issues/278)) ([6ad6379](https://github.com/mgd43b/manicule/commit/6ad63793c55f7ce6d8854d5134c280761ba9a7bc))
* stream re-embed shadow inspection ([#280](https://github.com/mgd43b/manicule/issues/280)) ([e0071ed](https://github.com/mgd43b/manicule/commit/e0071edbe1c033222e0b741e79c68e59cc23f395))

## [0.1.7](https://github.com/mgd43b/manicule/compare/v0.1.6...v0.1.7) (2026-08-22)


### Performance Improvements

* batch whole-index re-embedding ([#276](https://github.com/mgd43b/manicule/issues/276)) ([cf6a6c8](https://github.com/mgd43b/manicule/commit/cf6a6c8233c0c1f9c44b09191e55b14a63e38f7b))

## [0.1.6](https://github.com/mgd43b/manicule/compare/v0.1.5...v0.1.6) (2026-08-21)


### Bug Fixes

* **ingest:** batch and checkpoint rebuild replay and validation ([#274](https://github.com/mgd43b/manicule/issues/274)) ([68ed328](https://github.com/mgd43b/manicule/commit/68ed3288568985f4086f3c3d1c00c6835a929261))

## [0.1.5](https://github.com/mgd43b/manicule/compare/v0.1.4...v0.1.5) (2026-08-21)


### Features

* **storage:** give every stored vector a versioned checksum over its persisted bytes ([#273](https://github.com/mgd43b/manicule/issues/273)) ([734b5dd](https://github.com/mgd43b/manicule/commit/734b5dd1e1a5768c4c150d98f5be220e73929039))


### Performance Improvements

* **ci:** rebalance the test shards, and fix the writer that made them slow ([#271](https://github.com/mgd43b/manicule/issues/271)) ([a141829](https://github.com/mgd43b/manicule/commit/a141829df21471eec5223db204a4457ade8cbfdf))

## [0.1.4](https://github.com/mgd43b/manicule/compare/v0.1.3...v0.1.4) (2026-08-20)


### Bug Fixes

* **ingest:** renew the rebuild lease while a takeover replays its checkpoint ([#269](https://github.com/mgd43b/manicule/issues/269)) ([63ce9aa](https://github.com/mgd43b/manicule/commit/63ce9aab9f8d9d4d88286bc0dcc561b8a5181336))

## [0.1.3](https://github.com/mgd43b/manicule/compare/v0.1.2...v0.1.3) (2026-08-20)


### Features

* **storage:** execute the two derived-index lifecycles the storage document describes ([#267](https://github.com/mgd43b/manicule/issues/267)) ([d699371](https://github.com/mgd43b/manicule/commit/d699371a3b3b62db3e79c4a8b443e9b881623b14))

## [0.1.2](https://github.com/mgd43b/manicule/compare/v0.1.1...v0.1.2) (2026-08-20)


### Bug Fixes

* **connectors:** converge the Data Center inventory when a deep offset outlives the request timeout ([#260](https://github.com/mgd43b/manicule/issues/260)) ([90341cf](https://github.com/mgd43b/manicule/commit/90341cf16068bf6e781288fdbc12b26d1d372798))
* settle a failed rebuild, refuse a busy writer, and stop pages waiting on the fleet ([#266](https://github.com/mgd43b/manicule/issues/266)) ([08b4ecc](https://github.com/mgd43b/manicule/commit/08b4eccd54a341385ea0425a263d3686448a7447)), closes [#257](https://github.com/mgd43b/manicule/issues/257)

## [0.1.1](https://github.com/mgd43b/manicule/compare/v0.1.0...v0.1.1) (2026-08-19)


### Features

* **cli:** hand the session from your own Chrome to manicule via an extension ([#248](https://github.com/mgd43b/manicule/issues/248)) ([af62803](https://github.com/mgd43b/manicule/commit/af628039299ac6fe2367558235b792730015f0e2))
* **connectors:** make installed Chrome with a dedicated profile a login default ([#246](https://github.com/mgd43b/manicule/issues/246)) ([77922d1](https://github.com/mgd43b/manicule/commit/77922d1ba4cdea0aa128210470919459dadb206b))
* **parsing:** embed what a diagram states, not the syntax that draws it ([#253](https://github.com/mgd43b/manicule/issues/253)) ([219735d](https://github.com/mgd43b/manicule/commit/219735d0908f149aa3448eae87585756d9262ac2))


### Bug Fixes

* bound tokenizer work on large blocks, and keep the acquisition lease alive through synchronous preparation ([#255](https://github.com/mgd43b/manicule/issues/255)) ([dec9ea3](https://github.com/mgd43b/manicule/commit/dec9ea3783eaeca1bd2e7b3bb10391747b7e2951))
* **ingest:** verify the reusable manifest once, not once per worker that asks ([#256](https://github.com/mgd43b/manicule/issues/256)) ([fe1c904](https://github.com/mgd43b/manicule/commit/fe1c90461ec17cc6f2da1b5c96a39377dcddc52c))
* publish each distribution from its own environment ([#243](https://github.com/mgd43b/manicule/issues/243)) ([cca64bb](https://github.com/mgd43b/manicule/commit/cca64bb5bec7bafe9b2dc42a913e6e535946ddbc))
* rewrite README links so they resolve on PyPI ([#247](https://github.com/mgd43b/manicule/issues/247)) ([6ff01ba](https://github.com/mgd43b/manicule/commit/6ff01ba139dad50f9531d8fed14241094c61ea61))

## [0.1.0](https://github.com/mgd43b/manicule/compare/v0.1.0...v0.1.0) (2026-08-19)


### Features

* distribute manicule and manicule-mlx on PyPI ([7af475d](https://github.com/mgd43b/manicule/commit/7af475d21f68b0db07aa580dacaa8cfa9e7360b3))


### Bug Fixes

* fence rebuild evidence verification ([#218](https://github.com/mgd43b/manicule/issues/218)) ([e32ab5c](https://github.com/mgd43b/manicule/commit/e32ab5c0f0c880f86768758521de62fc8a810319))
* harden rebuild evidence publication fence ([#219](https://github.com/mgd43b/manicule/issues/219)) ([c08122d](https://github.com/mgd43b/manicule/commit/c08122d87b636b8bf0364df87006ac0e34690a54))
* make partial rebuild settlement honest ([#217](https://github.com/mgd43b/manicule/issues/217)) ([1716892](https://github.com/mgd43b/manicule/commit/1716892066fa2c591ca8926f11c996e0ee817ee4))
* make reset-index clear workspace identity durably ([#237](https://github.com/mgd43b/manicule/issues/237)) ([87b2c2e](https://github.com/mgd43b/manicule/commit/87b2c2edf2dd4b6fc3ffa449b9647e9063728ebe))

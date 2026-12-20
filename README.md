# Yomitori engine

[Yomitori Android 리더](https://github.com/vaporlocomotive-dev/Yomitori)에서 사용하는 OCR·번역·이미지 처리 엔진입니다. [Yakuyomi engine](https://github.com/joyeli/yakuyomi-engine)에서 파생되었으며, 기존 모듈 이름과 패키지 이름은 호환성을 위해 유지합니다.

This is the engine library for the [Yomitori Android reader](https://github.com/vaporlocomotive-dev/Yomitori), derived from [Yakuyomi engine](https://github.com/joyeli/yakuyomi-engine). It is not the reader APK. Existing module and package names are retained.

## Pipeline

```text
page bitmap
  → detection → OCR → region grouping        (on device)
  → text translation                        (configured endpoint)
  → text removal → typesetting              (on device)
  → result, analysis and processing state
```

Detection, OCR and AI text removal use NCNN on ARM64 Android. Typesetting uses Android graphics. The translation stage sends OCR text and region IDs to a configured OpenAI-compatible endpoint; it does not upload the page image. One page attempt is one logical translation request, with network retries accounted for separately. Compatible partial resumes request only unresolved targets.

The caller owns source preservation, files, queues and reader integration. Result and analysis contracts support unresolved OCR reporting, partial resume and re-rendering without repeating OCR or translation when retained materials are suitable. Do not treat failed, cancelled or partial work as completed.

기기 내 검출·OCR·원문 제거·식자와 텍스트 기반 서버 번역을 결합합니다. 사용자는 서버·모델·언어를 설정하며, 원본 보존과 파일 저장·대기열·리더 갱신은 호출 앱의 책임입니다. OCR과 번역의 정확도는 입력과 모델에 따라 달라집니다.

## Modules

| Module | Responsibility |
| --- | --- |
| `inference-core` | Shared NCNN/JNI runtime, detection, grouping and model management |
| `engine` | OCR, translation, removal, typesetting and pipeline contracts |
| `nightread-android` | Android integration for night reading, using the shared inference core |
| `app-sandbox` | Development harness for device experiments |
| `yakuyomi-nightread` | Pinned upstream night-reading submodule |

`engine` and `nightread-android` share `inference-core`; keep one native runtime. The nested [yakuyomi-nightread](https://github.com/joyeli/yakuyomi-nightread) repository remains upstream-maintained.

## Source and development

```sh
git clone --recurse-submodules https://github.com/vaporlocomotive-dev/yomitori-engine.git
cd yomitori-engine
```

The reader consumes this repository at `yakuyomi-engine/` through Gradle `includeBuild`. To build and validate the complete app, follow [Yomitori's build guide](https://github.com/vaporlocomotive-dev/Yomitori/blob/main/docs/BUILDING.md). Do not replace the pinned nested submodule with an arbitrary latest version.

Useful references:

- [Engine integration](engine/README.md)
- [Night-reading integration](nightread-android/README.md)
- [Model sources and licenses](docs/MODELS.md)
- [Model conversion](docs/BUILD_MODELS.md)
- [Parameters](docs/PARAMETERS.md)
- [Provider protocol](docs/PROVIDERS.md)

Some inherited documentation describes upstream defaults or historical measurements. The current source and the consuming app's configuration determine this fork's behavior; upstream measurements are not new benchmark results for Yomitori.

## Models and licensing

Model weights are not included in the source checkout or APK. [`models.json`](models.json) records download sources and checksums. Existing upstream model URLs remain upstream URLs; this fork does not claim to host those release assets. Model and font conditions can differ from the code license, especially for optional night-reading models. Preserve the notices in [docs/MODELS.md](docs/MODELS.md).

The engine retains [GPL-3.0](LICENSE) and upstream attribution. Credits include [Yakuyomi engine](https://github.com/joyeli/yakuyomi-engine), [manga-image-translator](https://github.com/zyddnys/manga-image-translator) for processing behavior, prompts and model sources, [NCNN](https://github.com/Tencent/ncnn) for inference, and [yakuyomi-nightread](https://github.com/joyeli/yakuyomi-nightread) for night-reading algorithms. The reader also retains its Mihon and Yakuyomi notices. This fork adds no model redistribution grant beyond the existing upstream terms.

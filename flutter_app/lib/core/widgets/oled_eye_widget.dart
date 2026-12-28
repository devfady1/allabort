import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../theme/app_tokens.dart';

/// Realistic 3D-layered OLED eye widget matching ALLABORT's upgraded 128×64 living eyes.
/// Features anatomical curved eyelids, 3D parallax dark pupils, dual glossy specular
/// catchlights, expressive animated eyebrows, saccadic idle gaze shifts, natural blinks,
/// and live syllable-synced eye choreography during `speaking` / `listening` / `thinking`.
class OledEyeWidget extends StatefulWidget {
  const OledEyeWidget({
    super.key,
    required this.mood,
    this.curiosity = false,
    this.isOnline = true,
    this.pipelineState = 'idle',
    this.spokenText,
    this.width = 56,
    this.height = 42,
    this.enableBlink = true,
  });

  final String mood;
  final bool curiosity;
  final bool isOnline;
  final String pipelineState;
  final String? spokenText;
  final double width;
  final double height;
  final bool enableBlink;

  static Color colorForMood(String mood, {bool isOnline = true}) {
    if (!isOnline) return AppColors.darkTextMuted;
    switch (mood.toUpperCase()) {
      case 'HAPPY':
        return AppColors.moodHappy;
      case 'ANGRY':
        return AppColors.moodAngry;
      case 'TIRED':
        return AppColors.moodTired;
      default:
        return AppColors.moodDefault;
    }
  }

  @override
  State<OledEyeWidget> createState() => _OledEyeWidgetState();
}

class _OledEyeWidgetState extends State<OledEyeWidget>
    with TickerProviderStateMixin {
  late final AnimationController _blinkController;
  late final AnimationController _gazeController;
  late final AnimationController _speechController;
  Timer? _blinkTimer;
  Timer? _gazeTimer;
  final _random = math.Random();

  Offset _fromGaze = Offset.zero;
  Offset _toGaze = Offset.zero;
  double _fromBrow = 0.0;
  double _toBrow = 0.0;

  bool get _isPipelineActive =>
      widget.isOnline &&
      widget.pipelineState.toLowerCase() != 'idle' &&
      widget.pipelineState.isNotEmpty;

  @override
  void initState() {
    super.initState();
    _blinkController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 90),
      reverseDuration: const Duration(milliseconds: 145),
    );
    _gazeController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 190),
    );
    _speechController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 2400),
    );
    _scheduleNextBlink();
    _scheduleNextIdleGaze();
    _syncSpeechLoop();
  }

  @override
  void didUpdateWidget(covariant OledEyeWidget oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.enableBlink != widget.enableBlink ||
        oldWidget.isOnline != widget.isOnline) {
      _blinkTimer?.cancel();
      _gazeTimer?.cancel();
      _scheduleNextBlink();
      _scheduleNextIdleGaze();
    }
    if (oldWidget.pipelineState != widget.pipelineState ||
        oldWidget.isOnline != widget.isOnline) {
      _syncSpeechLoop();
    }
  }

  void _syncSpeechLoop() {
    if (_isPipelineActive && widget.enableBlink) {
      if (!_speechController.isAnimating) {
        _speechController.repeat();
      }
    } else if (_speechController.isAnimating) {
      _speechController.stop();
    }
  }

  void _scheduleNextBlink({int? overrideDelayMs}) {
    _blinkTimer?.cancel();
    if (!widget.enableBlink || !widget.isOnline) return;
    final delayMs = overrideDelayMs ?? (3200 + _random.nextInt(1800));
    _blinkTimer = Timer(Duration(milliseconds: delayMs), () async {
      if (!mounted) return;
      await _blinkController.forward();
      if (!mounted) return;
      await _blinkController.reverse();
      if (!mounted) return;
      final doDoubleBlink = overrideDelayMs == null && _random.nextInt(5) == 0;
      _scheduleNextBlink(overrideDelayMs: doDoubleBlink ? 140 : null);
    });
  }

  void _scheduleNextIdleGaze() {
    _gazeTimer?.cancel();
    if (!widget.enableBlink || !widget.isOnline) return;
    final delayMs = 1800 + _random.nextInt(1600);
    _gazeTimer = Timer(Duration(milliseconds: delayMs), () {
      if (!mounted) return;
      if (!_isPipelineActive) {
        _fromGaze = Offset.lerp(_fromGaze, _toGaze, _gazeController.value) ??
            _toGaze;
        _fromBrow = _fromBrow + (_toBrow - _fromBrow) * _gazeController.value;

        final pick = _random.nextInt(7);
        if (pick <= 1) {
          _toGaze = Offset.zero;
          _toBrow = 0.0;
        } else {
          final gx = (_random.nextDouble() * 2 - 1) * 0.85;
          final gy = (_random.nextDouble() * 2 - 1) * 0.55;
          _toGaze = Offset(gx, gy);
          _toBrow = gy < -0.15 ? 0.35 : 0.05;
        }
        _gazeController.forward(from: 0);
      }
      _scheduleNextIdleGaze();
    });
  }

  @override
  void dispose() {
    _blinkTimer?.cancel();
    _gazeTimer?.cancel();
    _blinkController.dispose();
    _gazeController.dispose();
    _speechController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final eyeColor = OledEyeWidget.colorForMood(
      widget.mood,
      isOnline: widget.isOnline,
    );
    final disableAnimations =
        MediaQuery.maybeOf(context)?.disableAnimations ?? false;

    return AnimatedContainer(
      duration: disableAnimations
          ? Duration.zero
          : const Duration(milliseconds: 250),
      curve: Curves.easeOutCubic,
      width: widget.width,
      height: widget.height,
      decoration: BoxDecoration(
        color: AppColors.darkBgPrimary,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: widget.isOnline
              ? eyeColor.withValues(alpha: 0.38)
              : AppColors.darkBorderSubtle,
          width: 1,
        ),
        boxShadow: widget.isOnline
            ? [
                BoxShadow(
                  color: eyeColor.withValues(alpha: 0.16),
                  blurRadius: 12,
                  spreadRadius: 0,
                ),
              ]
            : null,
      ),
      child: Stack(
        children: [
          Positioned.fill(
            child: AnimatedBuilder(
              animation: Listenable.merge([
                _blinkController,
                _gazeController,
                _speechController,
              ]),
              builder: (context, _) {
                final curvedGazeT =
                    Curves.easeOutBack.transform(_gazeController.value);
                final idleGaze =
                    Offset.lerp(_fromGaze, _toGaze, curvedGazeT) ?? Offset.zero;
                final idleBrow =
                    _fromBrow + (_toBrow - _fromBrow) * curvedGazeT;

                return CustomPaint(
                  painter: _OledEyesPainter(
                    mood: widget.mood.toUpperCase(),
                    curiosity: widget.curiosity,
                    isOnline: widget.isOnline,
                    pipelineState: widget.pipelineState.toLowerCase(),
                    spokenText: widget.spokenText,
                    color: eyeColor,
                    blinkProgress:
                        disableAnimations ? 0 : _blinkController.value,
                    idleGaze: disableAnimations ? Offset.zero : idleGaze,
                    idleBrow: disableAnimations ? 0.0 : idleBrow,
                    speechPhase:
                        disableAnimations ? 0.0 : _speechController.value,
                  ),
                );
              },
            ),
          ),
          if (widget.curiosity && widget.isOnline)
            Positioned(
              top: 4,
              right: 4,
              child: Container(
                width: 6,
                height: 6,
                decoration: BoxDecoration(
                  color: AppColors.curiosity,
                  shape: BoxShape.circle,
                  boxShadow: [
                    BoxShadow(
                      color: AppColors.curiosity.withValues(alpha: 0.6),
                      blurRadius: 4,
                    ),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }
}

class _OledEyesPainter extends CustomPainter {
  _OledEyesPainter({
    required this.mood,
    required this.curiosity,
    required this.isOnline,
    required this.pipelineState,
    required this.spokenText,
    required this.color,
    required this.blinkProgress,
    required this.idleGaze,
    required this.idleBrow,
    required this.speechPhase,
  });

  final String mood;
  final bool curiosity;
  final bool isOnline;
  final String pipelineState;
  final String? spokenText;
  final Color color;
  final double blinkProgress;
  final Offset idleGaze;
  final double idleBrow;
  final double speechPhase;

  @override
  void paint(Canvas canvas, Size size) {
    final detailed = size.width >= 90;
    final text = spokenText ?? '';
    final isQuestion =
        curiosity || text.contains('?') || text.contains('؟');
    final isExclamation = text.contains('!');

    // Compute live oculomotor gaze, syllable pulse, pupil dilation & brow posture
    double gazeX = idleGaze.dx;
    double gazeY = idleGaze.dy;
    double syllablePulse = 0.0;
    double speechSmile = 0.0;
    double pupilDilate = 1.0;
    double browLiftL = idleBrow;
    double browLiftR = curiosity ? idleBrow + 0.55 : idleBrow;
    double headTilt = 0.0;

    if (pipelineState == 'listening') {
      gazeX = 0.0;
      gazeY = -0.15;
      pupilDilate = 1.18;
      browLiftL = 0.65;
      browLiftR = 0.65;
    } else if (pipelineState == 'thinking') {
      final t = speechPhase * 2 * math.pi;
      gazeX = math.sin(t) > 0 ? 0.85 : -0.85;
      gazeY = -0.72;
      pupilDilate = 0.92;
      browLiftL = gazeX < 0 ? 0.55 : -0.1;
      browLiftR = gazeX > 0 ? 0.55 : -0.1;
    } else if (pipelineState == 'speaking') {
      final t = speechPhase * 2 * math.pi;
      // Multi-harmonic Arabic syllable envelope + brief clause pause every cycle
      final clauseGate = math.sin(t * 0.5).abs() > 0.18 ? 1.0 : 0.0;
      final rawSyllable = (0.55 * math.sin(t * 3.0).abs() +
              0.45 * math.cos(t * 5.0 + 0.7).abs()) *
          clauseGate;
      syllablePulse = rawSyllable.clamp(0.0, 1.0);

      if (clauseGate < 0.5) {
        // Brief comma/breath pause -> thoughtful glance aside!
        gazeX = math.cos(t) >= 0 ? 0.78 : -0.78;
        gazeY = isQuestion ? -0.35 : 0.12;
      } else {
        // Engaging conversational gaze locked near listener with expressive micro-gestures
        gazeX = math.sin(t * 1.5) * (isExclamation ? 0.42 : 0.28);
        gazeY = -0.10 - syllablePulse * 0.22;
      }
      pupilDilate = 1.05 + syllablePulse * 0.14;
      browLiftL = 0.25 + syllablePulse * 0.65;
      browLiftR = browLiftL + (isQuestion ? 0.45 : 0.0);
      headTilt = math.sin(t) * syllablePulse * 0.025 * size.height;
      if (mood != 'ANGRY' && mood != 'TIRED') {
        speechSmile = (syllablePulse * 0.45).clamp(0.0, 0.48);
      }
    }

    final centerY = size.height * 0.54;
    final leftHomeX = size.width * 0.31;
    final rightHomeX = size.width * 0.69;
    final baseW = size.width * 0.24;
    final baseH = size.height * 0.42;

    final maxShiftX = size.width * 0.055;
    final maxShiftY = size.height * 0.065;
    final openness = (1.0 - blinkProgress * 0.90).clamp(0.10, 1.0);
    final talkScaleH = 1.0 + syllablePulse * 0.13;
    final talkLiftY = -syllablePulse * size.height * 0.035;

    final rightScale = (curiosity || isQuestion) ? 1.10 : 1.0;
    final rightOffsetY = (curiosity ? -size.height * 0.035 : 0.0) + headTilt;
    final leftOffsetY = -headTilt;

    final leftCenter = Offset(
      leftHomeX + gazeX * maxShiftX,
      centerY + gazeY * maxShiftY + talkLiftY + leftOffsetY,
    );
    final rightCenter = Offset(
      rightHomeX + gazeX * maxShiftX,
      centerY + gazeY * maxShiftY + talkLiftY + rightOffsetY,
    );

    _drawRealisticEye(
      canvas: canvas,
      center: leftCenter,
      w: baseW,
      h: baseH * openness * talkScaleH,
      fullH: baseH,
      isLeft: true,
      gaze: Offset(gazeX, gazeY),
      pupilDilate: pupilDilate,
      browLift: browLiftL,
      speechSmile: speechSmile,
      detailed: detailed,
    );

    _drawRealisticEye(
      canvas: canvas,
      center: rightCenter,
      w: baseW * rightScale,
      h: baseH * openness * talkScaleH * rightScale,
      fullH: baseH * rightScale,
      isLeft: false,
      gaze: Offset(gazeX, gazeY),
      pupilDilate: pupilDilate,
      browLift: browLiftR,
      speechSmile: speechSmile,
      detailed: detailed,
    );
  }

  void _drawRealisticEye({
    required Canvas canvas,
    required Offset center,
    required double w,
    required double h,
    required double fullH,
    required bool isLeft,
    required Offset gaze,
    required double pupilDilate,
    required double browLift,
    required double speechSmile,
    required bool detailed,
  }) {
    // 1. Draw expressive floating eyebrow
    if (detailed || mood == 'ANGRY' || curiosity) {
      _drawEyebrow(canvas, center, w, fullH, isLeft, browLift);
    }

    // Full HAPPY crescent smile mode when not mid-blink
    if (mood == 'HAPPY' && speechSmile < 0.01 && pipelineState != 'listening') {
      _drawHappyEye(canvas, center, w, h);
      return;
    }

    final effH = mood == 'TIRED' ? (h * 0.54).clamp(3.0, h) : h;
    final effCenter = mood == 'TIRED'
        ? Offset(center.dx, center.dy + fullH * 0.10)
        : center;

    // Build anatomical curved eye clip path
    final eyePath = _buildEyeContourPath(
      center: effCenter,
      w: w,
      h: effH,
      isLeft: isLeft,
      speechSmile: speechSmile,
    );

    // Outer ambient glow
    if (isOnline && detailed) {
      canvas.drawPath(
        eyePath,
        Paint()
          ..color = color.withValues(alpha: 0.25)
          ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 6),
      );
    }

    // 2. Layered 3D luminous iris/sclera gradient fill
    final rect = Rect.fromCenter(center: effCenter, width: w, height: effH);
    final irisPaint = Paint()
      ..isAntiAlias = true
      ..shader = RadialGradient(
        center: Alignment(gaze.dx * 0.35, gaze.dy * 0.35 - 0.1),
        radius: 0.85,
        colors: [
          Color.lerp(color, Colors.white, 0.38)!,
          color,
          Color.lerp(color, const Color(0xFF040812), 0.28)!,
        ],
        stops: const [0.0, 0.62, 1.0],
      ).createShader(rect);

    canvas.save();
    canvas.clipPath(eyePath);
    canvas.drawRect(rect.inflate(2), irisPaint);

    // 3. 3D Parallax Dark Pupil + Dual Glossy Specular Catchlights
    if (effH >= fullH * 0.24) {
      final vergence = gaze.dx.abs() < 0.2 ? (isLeft ? 0.06 : -0.06) : 0.0;
      final pupilCenter = Offset(
        effCenter.dx + (gaze.dx * 0.48 + vergence) * (w * 0.34),
        effCenter.dy + (gaze.dy * 0.46) * (effH * 0.32),
      );
      final basePupilR = math.min(w, fullH) * 0.24 * pupilDilate;
      final pupilR = basePupilR.clamp(1.8, w * 0.36);

      // Subtle deeper iris ring around pupil
      if (detailed) {
        canvas.drawCircle(
          pupilCenter,
          pupilR * 1.32,
          Paint()
            ..color = Color.lerp(color, const Color(0xFF05080E), 0.45)!
            ..isAntiAlias = true,
        );
      }

      // Deep velvet pupil core
      canvas.drawCircle(
        pupilCenter,
        pupilR,
        Paint()
          ..color = const Color(0xFF05080E)
          ..isAntiAlias = true,
      );

      // Primary top-left glossy specular catchlight
      final glint1Center = Offset(
        pupilCenter.dx - pupilR * 0.42,
        pupilCenter.dy - pupilR * 0.42,
      );
      canvas.drawCircle(
        glint1Center,
        (pupilR * 0.36).clamp(1.0, 4.5),
        Paint()
          ..color = Colors.white.withValues(alpha: 0.96)
          ..isAntiAlias = true,
      );

      // Secondary bottom-right pinpoint light reflection
      if (pupilR >= 2.8) {
        final glint2Center = Offset(
          pupilCenter.dx + pupilR * 0.38,
          pupilCenter.dy + pupilR * 0.38,
        );
        canvas.drawCircle(
          glint2Center,
          (pupilR * 0.17).clamp(0.7, 2.2),
          Paint()
            ..color = Colors.white.withValues(alpha: 0.80)
            ..isAntiAlias = true,
        );
      }
    }
    canvas.restore();

    // Crisp luminous rim + subtle upper eyelid crease
    if (detailed) {
      canvas.drawPath(
        eyePath,
        Paint()
          ..color = Color.lerp(color, Colors.white, 0.25)!.withValues(alpha: 0.55)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.0
          ..isAntiAlias = true,
      );
    }
  }

  Path _buildEyeContourPath({
    required Offset center,
    required double w,
    required double h,
    required bool isLeft,
    required double speechSmile,
  }) {
    final left = center.dx - w / 2;
    final right = center.dx + w / 2;
    final top = center.dy - h / 2;
    final bottom = center.dy + h / 2;

    if (mood == 'ANGRY') {
      final slant = h * 0.36;
      final inTop = isLeft ? top + slant : top;
      final outTop = isLeft ? top : top + slant;
      final path = Path()
        ..moveTo(left, outTop + h * 0.12)
        ..quadraticBezierTo(center.dx, (outTop + inTop) * 0.5, right, inTop + h * 0.12)
        ..lineTo(right, bottom - h * 0.22)
        ..quadraticBezierTo(center.dx, bottom + h * 0.06, left, bottom - h * 0.22)
        ..close();
      return path;
    }

    // Organic curved almond/oval contour with Duchenne lower-lid smile push-up
    final smilePush = speechSmile * h * 0.45;
    final r = Radius.circular(math.min(w, h) * 0.42);
    if (smilePush <= 0.5) {
      return Path()
        ..addRRect(
          RRect.fromRectAndRadius(
            Rect.fromCenter(center: center, width: w, height: h),
            r,
          ),
        );
    }

    final path = Path()
      ..moveTo(left, center.dy)
      ..quadraticBezierTo(left, top, center.dx, top)
      ..quadraticBezierTo(right, top, right, center.dy)
      ..quadraticBezierTo(right, bottom, center.dx + w * 0.22, bottom - smilePush * 0.6)
      ..quadraticBezierTo(center.dx, bottom - smilePush, center.dx - w * 0.22, bottom - smilePush * 0.6)
      ..quadraticBezierTo(left, bottom, left, center.dy)
      ..close();
    return path;
  }

  void _drawEyebrow(
    Canvas canvas,
    Offset center,
    double w,
    double fullH,
    bool isLeft,
    double browLift,
  ) {
    final browY = center.dy - fullH * 0.60 - browLift * fullH * 0.14;
    final halfW = w * 0.48;
    final tilt = mood == 'ANGRY'
        ? fullH * 0.16
        : (mood == 'TIRED' ? -fullH * 0.08 : -browLift * fullH * 0.05);
    final leftY = isLeft ? browY - tilt * 0.5 : browY + tilt;
    final rightY = isLeft ? browY + tilt : browY - tilt * 0.5;

    final path = Path()
      ..moveTo(center.dx - halfW, leftY)
      ..quadraticBezierTo(
        center.dx,
        browY - fullH * 0.12,
        center.dx + halfW,
        rightY,
      );

    canvas.drawPath(
      path,
      Paint()
        ..color = color.withValues(alpha: 0.88)
        ..style = PaintingStyle.stroke
        ..strokeWidth = (w * 0.085).clamp(1.4, 3.2)
        ..strokeCap = StrokeCap.round
        ..isAntiAlias = true,
    );
  }

  void _drawHappyEye(Canvas canvas, Offset center, double w, double h) {
    final stroke = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = (w * 0.24).clamp(2.0, 4.4)
      ..strokeCap = StrokeCap.round
      ..isAntiAlias = true;
    final rect = Rect.fromCenter(
      center: Offset(center.dx, center.dy + h * 0.18),
      width: w * 1.08,
      height: h * 0.95,
    );
    canvas.drawArc(rect, math.pi * 1.06, math.pi * 0.88, false, stroke);
  }

  @override
  bool shouldRepaint(covariant _OledEyesPainter oldDelegate) {
    return oldDelegate.mood != mood ||
        oldDelegate.curiosity != curiosity ||
        oldDelegate.isOnline != isOnline ||
        oldDelegate.pipelineState != pipelineState ||
        oldDelegate.spokenText != spokenText ||
        oldDelegate.color != color ||
        oldDelegate.blinkProgress != blinkProgress ||
        oldDelegate.idleGaze != idleGaze ||
        oldDelegate.idleBrow != idleBrow ||
        oldDelegate.speechPhase != speechPhase;
  }
}

using System;
using System.Numerics;
using OpenToolkit.Graphics.OpenGL4;
using Robust.Shared;
using Robust.Shared.Graphics;
using Robust.Shared.Maths;

namespace Robust.Client.Graphics.Clyde
{
    internal partial class Clyde
    {
        // Distances below are in light map texels.
        private const int RadianceCascadesProbeSpacing = 2;
        private const int RadianceCascadesBaseRayLength = 2;
        private const int RadianceCascadesMaxCount = 6;

        // Must match MAX_STEPS in radiance-cascades.swsl.
        private const int RadianceCascadesMaxSteps = 128;

        // Longer strides could step over a one tile thick wall.
        private const float RadianceCascadesMaxStrideTiles = 0.4f;

        private ClydeHandle _radianceSceneShaderHandle;
        private ClydeHandle _radianceOccluderShaderHandle;
        private ClydeHandle _radianceCascadeShaderHandle;
        private ClydeHandle _radianceApplyShaderHandle;

        private bool _radianceCascadesEnabled;
        private float _radianceCascadesBounce;
        private float _radianceCascadesScatter;

        private void InitRadianceCascades()
        {
            _cfg.OnValueChanged(CVars.LightRadianceCascades, val => _radianceCascadesEnabled = val, true);
            _cfg.OnValueChanged(CVars.LightRadianceCascadesBounce, val => _radianceCascadesBounce = Math.Max(val, 0), true);
            _cfg.OnValueChanged(CVars.LightRadianceCascadesScatter, val => _radianceCascadesScatter = Math.Max(val, 0), true);
        }

        /// <remarks>
        /// Expects the light render target to be bound with the light stencil and additive blending set up.
        /// </remarks>
        private void DrawRadianceCascades(Viewport viewport, IEye eye, Color ambient)
        {
            if (!_radianceCascadesEnabled || !_hasGLFloatFramebuffers)
            {
                viewport.DisposeRadianceCascades();
                return;
            }

            using var _ = DebugGroup(nameof(DrawRadianceCascades));
            using var _p = _prof.Group("RadianceCascades");

            var sceneSize = viewport.LightRenderTarget.Size;
            var (cascadeCount, probeCount) = GetRadianceCascadesLayout(sceneSize);
            var cascadeSize = probeCount * 2;
            EnsureRadianceCascadesTargets(viewport, sceneSize, cascadeSize);

            var scene = viewport.RadianceSceneTarget!;
            var target = viewport.RadianceCascadeTarget1!;
            var upper = viewport.RadianceCascadeTarget2!;

            IsStencilling = false;
            IsBlending = false;

            DrawRadianceScene(viewport, scene, ambient);

            var texelsPerTile = EyeManager.PixelsPerMeter * viewport.RenderScale.Y / eye.Zoom.Y
                * sceneSize.Y / viewport.Size.Y;

            var shader = _loadedShaders[_radianceCascadeShaderHandle].Program;
            shader.Use();
            GL.Viewport(0, 0, cascadeSize.X, cascadeSize.Y);
            CheckGlError();

            for (var i = cascadeCount - 1; i >= 0; i--)
            {
                BindRenderTargetImmediate(RtToLoaded(target));
                SetupGlobalUniformsImmediate(shader, scene.Texture);

                SetTexture(TextureUnit.Texture0, scene.Texture);
                shader.SetUniformTextureMaybe(UniIMainTexture, TextureUnit.Texture0);
                SetTexture(TextureUnit.Texture1, upper.Texture);
                shader.SetUniformTextureMaybe("upperCascade", TextureUnit.Texture1);

                var rayLength = RadianceCascadesBaseRayLength << (2 * i);
                var stride = Math.Clamp(
                    rayLength / 32f,
                    1f,
                    Math.Max(1f, texelsPerTile * RadianceCascadesMaxStrideTiles));
                var steps = (int) Math.Clamp(MathF.Ceiling(rayLength / stride), 1, RadianceCascadesMaxSteps);

                shader.SetUniformMaybe("sceneSize", (Vector2) sceneSize);
                shader.SetUniformMaybe("cascadeSize", (Vector2) cascadeSize);
                shader.SetUniformMaybe("probeCount", (Vector2) probeCount / (1 << i));
                shader.SetUniformMaybe("probeSpacing", (float) (RadianceCascadesProbeSpacing << i));
                shader.SetUniformMaybe("directionGrid", (float) (2 << i));
                shader.SetUniformMaybe("rayStart", RadianceCascadesBaseRayLength * ((1 << (2 * i)) - 1) / 3f);
                shader.SetUniformMaybe("rayStride", rayLength / (float) steps);
                shader.SetUniformMaybe("raySteps", (float) steps);
                shader.SetUniformMaybe("hasUpper", i == cascadeCount - 1 ? 0f : 1f);
                shader.SetUniformMaybe("bounce", _radianceCascadesBounce);
                shader.SetUniformMaybe("scatter", _radianceCascadesScatter / texelsPerTile);

                _drawQuad(Vector2.Zero, Vector2.One, Matrix3x2.Identity, shader);

                (target, upper) = (upper, target);
            }

            BindRenderTargetImmediate(RtToLoaded(viewport.LightRenderTarget));
            GL.Viewport(0, 0, sceneSize.X, sceneSize.Y);
            CheckGlError();

            // The stencil keeps bounced light out of areas hidden by FOV.
            IsStencilling = true;
            IsBlending = true;

            shader = _loadedShaders[_radianceApplyShaderHandle].Program;
            shader.Use();
            SetupGlobalUniformsImmediate(shader, upper.Texture);
            SetTexture(TextureUnit.Texture0, upper.Texture);
            shader.SetUniformTextureMaybe(UniIMainTexture, TextureUnit.Texture0);
            shader.SetUniformMaybe("sceneSize", (Vector2) sceneSize);
            shader.SetUniformMaybe("cascadeSize", (Vector2) cascadeSize);
            shader.SetUniformMaybe("probeCount", (Vector2) probeCount);
            shader.SetUniformMaybe("probeSpacing", (float) RadianceCascadesProbeSpacing);
            _drawQuad(Vector2.Zero, Vector2.One, Matrix3x2.Identity, shader);
        }

        private void DrawRadianceScene(Viewport viewport, RenderTexture scene, Color ambient)
        {
            BindRenderTargetImmediate(RtToLoaded(scene));
            GL.Viewport(0, 0, scene.Size.X, scene.Size.Y);
            CheckGlError();

            var light = viewport.LightRenderTarget.Texture;
            var shader = _loadedShaders[_radianceSceneShaderHandle].Program;
            shader.Use();
            SetupGlobalUniformsImmediate(shader, light);
            SetTexture(TextureUnit.Texture0, light);
            shader.SetUniformTextureMaybe(UniIMainTexture, TextureUnit.Texture0);
            // Not passed as Color: that converts to linear, while the light map is cleared with the raw value.
            shader.SetUniformMaybe("ambientColor", new Vector4(ambient.R, ambient.G, ambient.B, ambient.A));
            _drawQuad(Vector2.Zero, Vector2.One, Matrix3x2.Identity, shader);

            shader = _loadedShaders[_radianceOccluderShaderHandle].Program;
            shader.Use();
            SetupGlobalUniformsImmediate(shader, null);
            BindVertexArray(_occlusionMaskVao.Handle);
            CheckGlError();
            GL.DrawElements(
                PrimitiveType.Triangles,
                _occlusionMaskDataLength,
                DrawElementsType.UnsignedShort,
                IntPtr.Zero);
            CheckGlError();
            _debugStats.LastGLDrawCalls += 1;
        }

        private static (int CascadeCount, Vector2i ProbeCount) GetRadianceCascadesLayout(Vector2i sceneSize)
        {
            var diagonal = ((Vector2) sceneSize).Length();
            var count = 1;
            while (count < RadianceCascadesMaxCount
                   && RadianceCascadesBaseRayLength * ((1 << (2 * count)) - 1) / 3f < diagonal)
            {
                count++;
            }

            // Each cascade halves the probe count, so it has to divide evenly all the way up.
            var step = RadianceCascadesProbeSpacing << (count - 1);
            var probes = new Vector2i(
                (sceneSize.X + step - 1) / step << (count - 1),
                (sceneSize.Y + step - 1) / step << (count - 1));

            return (count, probes);
        }

        private void EnsureRadianceCascadesTargets(Viewport viewport, Vector2i sceneSize, Vector2i cascadeSize)
        {
            if (viewport.RadianceSceneTarget?.Size == sceneSize
                && viewport.RadianceCascadeTarget1?.Size == cascadeSize)
            {
                return;
            }

            viewport.DisposeRadianceCascades();

            var format = new RenderTargetFormatParameters(RenderTargetColorFormat.Rgba16F);

            viewport.RadianceSceneTarget = CreateRenderTarget(
                sceneSize,
                format,
                name: $"{viewport.Name}-{nameof(viewport.RadianceSceneTarget)}");

            viewport.RadianceCascadeTarget1 = CreateRenderTarget(
                cascadeSize,
                format,
                new TextureSampleParameters { Filter = true },
                $"{viewport.Name}-{nameof(viewport.RadianceCascadeTarget1)}");

            viewport.RadianceCascadeTarget2 = CreateRenderTarget(
                cascadeSize,
                format,
                new TextureSampleParameters { Filter = true },
                $"{viewport.Name}-{nameof(viewport.RadianceCascadeTarget2)}");
        }
    }
}

using System.Net;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

internal static class Program
{
    [STAThread]
    static void Main(string[] args)
    {
        ApplicationConfiguration.Initialize();
        try
        {
            var server = CreateServer();
            server.StartAsync().GetAwaiter().GetResult();
            try
            {
                var origin = server.Urls.Single();
                if (args.Contains("--self-test")) VerifyAssets(origin).GetAwaiter().GetResult();
                else RunWindow(origin);
            }
            finally { server.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        }
        catch (Exception ex)
        {
            Environment.ExitCode = 1;
            if (!args.Contains("--self-test")) Report(ex);
            else Console.Error.WriteLine(ex);
        }
    }

    static async Task VerifyAssets(string origin)
    {
        using var client = new System.Net.Http.HttpClient(new System.Net.Http.HttpClientHandler { UseProxy = false });
        foreach (var path in new[] { "/", "/lab.mjs", "/lab.css", "/motion.mjs", "/controller.mjs",
            "/predictor.mjs", "/model.json", "/motion/vision/vision_bundle.mjs",
            "/motion/vision/wasm/vision_wasm_internal.js", "/motion/vision/wasm/vision_wasm_nosimd_internal.js",
            "/motion/vision/wasm/vision_wasm_nosimd_internal.wasm", "/motion/pose_landmarker_lite.task", "/motion/vision/wasm/vision_wasm_internal.wasm" })
        {
            using var response = await client.GetAsync(origin + path);
            if (!response.IsSuccessStatusCode || !(response.Content.Headers.ContentLength > 0) ||
                (path.EndsWith(".wasm") && response.Content.Headers.ContentType?.MediaType != "application/wasm"))
                throw new InvalidDataException("Missing or invalid embedded file " + path);
        }
        _ = CoreWebView2Environment.GetAvailableBrowserVersionString();
    }

    static void Report(Exception ex) => MessageBox.Show(
        ex is WebView2RuntimeNotFoundException
            ? "Instalirajte Microsoft Edge WebView2 Runtime i ponovo pokrenite aplikaciju."
            : "Pokretanje aplikacije nije uspjelo. Pokušajte ponovo.", "Analiza pokreta", MessageBoxButtons.OK, MessageBoxIcon.Error);

    static WebApplication CreateServer()
    {
        var assembly = typeof(Program).Assembly;
        var assets = assembly.GetManifestResourceNames()
            .ToDictionary(name => "/" + name.Replace('\\', '/').ReplacePrefix(), name => name);
        var builder = WebApplication.CreateSlimBuilder(new WebApplicationOptions {
            ContentRootPath = AppContext.BaseDirectory
        });
        builder.Logging.ClearProviders();
        // Samo lokalni WebView koristi ugrađene resurse. Sistem bira slobodan port.
        builder.WebHost.ConfigureKestrel(options => options.Listen(IPAddress.Loopback, 0));
        var server = builder.Build();
        server.Run(async context =>
        {
            var req = context.Request;
            var res = context.Response;
            var path = req.Path.Value;
            if (req.Host.Host != "127.0.0.1" || req.Method != "GET" || path == null ||
                !assets.TryGetValue(path == "/" ? "/index.html" : path, out var name))
            {
                res.StatusCode = 404;
                return;
            }
            res.Headers["Cross-Origin-Resource-Policy"] = "same-origin";
            res.Headers["X-Frame-Options"] = "DENY";
            res.ContentType = Path.GetExtension(name) switch {
                ".html" => "text/html; charset=utf-8",
                ".js" or ".mjs" => "text/javascript; charset=utf-8",
                ".wasm" => "application/wasm",
                ".json" => "application/json",
                ".css" => "text/css",
                ".svg" => "image/svg+xml",
                ".woff2" => "font/woff2",
                ".png" => "image/png",
                ".txt" => "text/plain",
                _ => "application/octet-stream"
            };
            using var stream = assembly.GetManifestResourceStream(name)!;
            res.ContentLength = stream.Length;
            await stream.CopyToAsync(res.Body, context.RequestAborted);
        });
        return server;
    }

    static string ReplacePrefix(this string name) => name.StartsWith("ui/") ? name[3..] : name;

    static void RunWindow(string origin)
    {
        using var window = new Form {
            Text = "Analiza pokreta", StartPosition = FormStartPosition.CenterScreen,
            BackColor = Color.FromArgb(12, 19, 32), MinimumSize = new Size(800, 560),
            WindowState = FormWindowState.Maximized
        };
        var browser = new WebView2 { Dock = DockStyle.Fill, DefaultBackgroundColor = window.BackColor };
        window.Controls.Add(browser);
        window.Shown += async (_, _) =>
        {
            try
            {
                var profile = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "MotionLab", "WebView2");
                var env = await CoreWebView2Environment.CreateAsync(userDataFolder: profile);
                if (window.IsDisposed) return;
                await browser.EnsureCoreWebView2Async(env);
                if (window.IsDisposed) return;
                var core = browser.CoreWebView2;
                bool Local(string url) => Uri.TryCreate(url, UriKind.Absolute, out var uri)
                    && uri.GetLeftPart(UriPartial.Authority) == origin;
                core.NavigationStarting += (_, e) => e.Cancel = !Local(e.Uri);
                core.NewWindowRequested += (_, e) => e.Handled = true;
                core.PermissionRequested += (_, e) =>
                {
                    e.SavesInProfile = false;
                    e.State = Local(e.Uri) && e.PermissionKind == CoreWebView2PermissionKind.Camera
                        ? CoreWebView2PermissionState.Allow : CoreWebView2PermissionState.Deny;
                };
                core.Navigate(origin + "/");
            }
            catch (Exception ex)
            {
                if (!window.IsDisposed) { Report(ex); window.Close(); }
            }
        };
        Application.Run(window);
    }
}

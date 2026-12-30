/** @type {import('next').NextConfig} */
const apiProxyTarget = process.env.GEOTRADE_API_PROXY_TARGET?.replace(/\/$/, "");

const nextConfig = {
  reactStrictMode: true,
  allowedDevOrigins: ["127.0.0.1"],
  async rewrites() {
    if (!apiProxyTarget) return [];
    return [
      {
        source: "/api/v1/:path*",
        destination: `${apiProxyTarget}/api/v1/:path*`
      }
    ];
  }
};

export default nextConfig;
